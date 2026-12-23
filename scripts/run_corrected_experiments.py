#!/usr/bin/env python3
"""Corrected real-audio experiments (fold-safe, leakage-safe) + ablations.

Runs detached-friendly, one job at a time, saves per-run results incrementally.
"""
from __future__ import annotations

import argparse, csv, json, math, os, platform, random, subprocess, sys, time, traceback
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# make local imports work when run from repo root
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from ecosentry import arch3_dataset as a3
from ecosentry.arch1_audio import extract_mel_spectrogram
from ecosentry.arch2_spikes import convert_mel_to_spikes
from ecosentry.arch4_training import SpikingNetwork, evaluate, train_snn, softmax
from ecosentry.arch5_inference import EcoSentryInference
from ecosentry.config import AudioConfig, CLASS_NAMES, DatasetConfig, EcoSentryConfig, SNNConfig, SpikeConfig
from ecosentry.synth import SynthSample, build_corpus
from esc50_loader import load_esc50_corpus
from fsc22_loader import load_fsc22_corpus
from urbansound8k_loader import load_urbansound8k_corpus

CLASS_IDS = {n:i for i,n in enumerate(CLASS_NAMES)}


def now(): return time.strftime('%Y-%m-%d %H:%M:%S')


def mem_info():
    try:
        out = subprocess.check_output(['sysctl','-n','hw.memsize']).decode().strip()
        total = int(out)/1024**3
        vs = subprocess.check_output(['vm_stat']).decode()
        import re
        ps=16384
        def get(name):
            m=re.search(rf'{name}:\s+(\d+)', vs); return int(m.group(1))*ps/1024**3 if m else 0
        return {'total_gb':round(total,2),'active_gb':round(get('Pages active'),2),'wired_gb':round(get('Pages wired down'),2),
                'compressed_gb':round(get('Pages occupied by compressor'),2),'freeish_gb':round(get('Pages free')+get('Pages inactive')+get('Pages speculative'),2)}
    except Exception as e:
        return {'error':str(e)}


def save_json(path, obj):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)


def load_json(path, default=None):
    path=Path(path)
    if not path.exists(): return default
    return json.loads(path.read_text())


def set_global_seed(seed:int):
    random.seed(seed)
    np.random.seed(seed)


def sample_key(s: SynthSample) -> str:
    # stable identity for per-clip predictions
    return f"{s.source}|{s.recording_id}|{s.label}|{s.fold}"


# ---------- FSC22 fold assignment (deterministic, recording-grouped) ----------
def assign_fsc22_folds(samples: List[SynthSample], n_folds:int=5, seed:int=42) -> None:
    # group by recording_id (source recording) to prevent leakage; stratify by label
    by_label: Dict[int, List[str]] = {}
    rec_label = {}
    for s in samples:
        rid = s.recording_id or s.source
        rec_label[rid] = s.label
    for rid, lab in rec_label.items():
        by_label.setdefault(lab, []).append(rid)
    rng = np.random.default_rng(seed)
    rec_to_fold = {}
    for lab, rids in by_label.items():
        rids = sorted(rids)
        rng.shuffle(rids)
        # round-robin for even fold sizes
        for i, rid in enumerate(rids):
            rec_to_fold[rid] = (i % n_folds) + 1
    for s in samples:
        rid = s.recording_id or s.source
        s.fold = int(rec_to_fold[rid])


# ---------- capped selection evenly across folds ----------
def cap_us8k_even(samples: List[SynthSample], cap_per_category:int, seed:int=42) -> Tuple[List[SynthSample], Dict]:
    # group by (class_name/category inferred from source) and fold
    # source format UrbanSound8K:{category}:fold{fold}
    rng = np.random.default_rng(seed)
    by_cat_fold: Dict[str, Dict[int, List[SynthSample]]] = {}
    for s in samples:
        cat = s.source.split(':')[1]
        fold = int(s.fold)
        by_cat_fold.setdefault(cat, {}).setdefault(fold, []).append(s)
    selected=[]; report={}
    folds = list(range(1,11))
    for cat, foldmap in by_cat_fold.items():
        base = cap_per_category // 10
        rem = cap_per_category % 10
        # distribute remainder to folds 1..rem
        want = {f: base + (1 if i < rem else 0) for i,f in enumerate(folds)}
        cat_sel=[]
        for f in folds:
            pool = list(foldmap.get(f, []))
            pool.sort(key=lambda x: x.recording_id or x.source)
            rng.shuffle(pool)
            take = want[f]
            if len(pool) <= take:
                chosen = pool
            else:
                chosen = pool[:take]
            cat_sel.extend(chosen)
            report.setdefault(cat,{})[f] = {'available':len(pool),'selected':len(chosen)}
        # if some folds had too few, top up from folds with surplus (deterministic)
        if len(cat_sel) < cap_per_category:
            chosen_ids = {id(x) for x in cat_sel}
            surplus=[]
            for f in folds:
                pool = list(foldmap.get(f, []))
                pool.sort(key=lambda x: x.recording_id or x.source)
                # stable order but we need deterministic surplus pick
                for s in pool:
                    if id(s) not in chosen_ids:
                        surplus.append((f,s))
            # deterministic shuffle
            surplus_names=[(f,(s.recording_id or s.source)) for f,s in surplus]
            idx=np.arange(len(surplus)); rng2=np.random.default_rng(seed+hash(cat)%100000)
            rng2.shuffle(idx)
            for j in idx:
                if len(cat_sel) >= cap_per_category: break
                cat_sel.append(surplus[j][1])
                f=surplus[j][0]
                report[cat][f]['selected'] += 1
        selected.extend(cat_sel)
    return selected, report


def cap_fsc22_even(samples: List[SynthSample], cap_per_category:int, seed:int=42) -> Tuple[List[SynthSample], Dict]:
    rng = np.random.default_rng(seed)
    by_cat_fold: Dict[str, Dict[int, List[SynthSample]]] = {}
    for s in samples:
        cat = s.source.split(':')[1]
        fold = int(s.fold)
        by_cat_fold.setdefault(cat, {}).setdefault(fold, []).append(s)
    selected=[]; report={}
    for cat, foldmap in by_cat_fold.items():
        folds=sorted(foldmap.keys())
        nfold=len(folds)
        base = cap_per_category // nfold
        rem = cap_per_category % nfold
        want = {f: base + (1 if i < rem else 0) for i,f in enumerate(folds)}
        cat_sel=[]
        for f in folds:
            pool=list(foldmap.get(f,[])); pool.sort(key=lambda x:x.recording_id or x.source)
            rng.shuffle(pool)
            take=want[f]
            chosen = pool if len(pool)<=take else pool[:take]
            cat_sel.extend(chosen)
            report.setdefault(cat,{})[f]={'available':len(pool),'selected':len(chosen)}
        selected.extend(cat_sel)
    return selected, report


# ---------- encoding ----------
def encode_samples(samples: List[SynthSample], base_cfg: EcoSentryConfig, n_frames:int, target_rate:float,
                   use_bandpass:bool=True, calibration_samples:int=12, verbose:bool=False, calib_indices:Optional[Sequence[int]]=None) -> Dict:
    # calibrate gain on training-only subset (no test leakage)
    if calib_indices is None:
        calib_indices = np.linspace(0, len(samples)-1, min(calibration_samples, len(samples))).astype(int)
    else:
        calib_indices = np.asarray(list(calib_indices))
        if len(calib_indices) == 0:
            calib_indices = np.linspace(0, len(samples)-1, min(calibration_samples, len(samples))).astype(int)
        if len(calib_indices) > calibration_samples:
            rng=np.random.default_rng(42)
            calib_indices = rng.choice(calib_indices, size=calibration_samples, replace=False)
    gains=[]
    for i in calib_indices:
        mel = extract_mel_spectrogram(samples[int(i)].audio, base_cfg.audio, samples[int(i)].sample_rate, n_frames, use_bandpass=use_bandpass)
        drive = (np.asarray(mel, dtype=np.float32) - base_cfg.audio.db_floor) / abs(base_cfg.audio.db_floor)
        drive = np.clip(drive,0,1)
        from ecosentry.arch2_spikes import calibrate_input_gain
        gains.append(calibrate_input_gain(drive, target_rate, base_cfg.spikes))
    gain=float(np.median(gains))
    spikes=np.zeros((len(samples), n_frames, base_cfg.audio.n_mels, 1), dtype=np.uint8)
    for i,s in enumerate(samples):
        mel = extract_mel_spectrogram(s.audio, base_cfg.audio, s.sample_rate, n_frames, use_bandpass=use_bandpass)
        spikes[i]=convert_mel_to_spikes(mel, base_cfg.spikes, db_floor=base_cfg.audio.db_floor, gain=gain)["spikes"]
        if verbose and (i+1)%200==0: print(f"  encoded {i+1}/{len(samples)}")
    labels=np.array([s.label for s in samples], dtype=np.int64)
    forests=np.array([s.forest for s in samples])
    meta=[{'source':s.source,'recording_id':s.recording_id,'fold':s.fold,'is_real':bool(s.is_real),'label':int(s.label),'label_name':CLASS_NAMES[s.label]} for s in samples]
    return {'spikes':spikes,'labels':labels,'forests':forests,'meta':meta,'gain':gain,'firing_rate':float(spikes.mean())}

# ---------- split helpers ----------

def fold_for_run(k:int, n_folds:int) -> int:
    return ((k-1) % n_folds) + 1

def next_fold(f:int, n_folds:int) -> int:
    return (f % n_folds) + 1

def two_fold_slice(k:int, n_folds:int) -> List[int]:
    # 2k-1,2k wrapped
    a=((2*k-2) % n_folds)+1
    b=((2*k-1) % n_folds)+1
    return [a,b]


def build_split(encoded:Dict, test_mask:np.ndarray, val_mask:np.ndarray, cfg:DatasetConfig,
                normalize:bool, augment:bool, seed:int) -> Dict:
    # explicit masks over encoded arrays; no reshuffle
    train_mask = ~(test_mask | val_mask)
    def take(mask):
        return encoded['spikes'][mask], encoded['labels'][mask], encoded['forests'][mask], [m for m,mm in zip(encoded['meta'], mask.tolist()) if mm]
    tr_sp, tr_y, tr_f, tr_m = take(train_mask)
    va_sp, va_y, va_f, va_m = take(val_mask)
    te_sp, te_y, te_f, te_m = take(test_mask)

    # normalization
    from ecosentry.arch3_dataset import apply_forest_normalization
    rng = np.random.default_rng(seed)
    tr_sp_n = apply_forest_normalization(tr_sp, tr_f, cfg, rng=np.random.default_rng(seed+10), enabled=normalize)
    va_sp_n = apply_forest_normalization(va_sp, va_f, cfg, rng=np.random.default_rng(seed+20), enabled=normalize)
    te_sp_n = apply_forest_normalization(te_sp, te_f, cfg, rng=np.random.default_rng(seed+30), enabled=normalize)

    # augmentation only on training
    if augment and len(tr_sp_n):
        aug_sp, aug_y = a3.create_augmented_dataset(tr_sp_n, tr_y, cfg)
        # build augmented meta (mark augmented)
        aug_meta = list(tr_m) + [dict(m, augmented=True) for m in tr_m] * (max(cfg.augmentation_factor-1,0))
        # create_augmented_dataset interleaves by factor in our version? check: it returns originals + factor-1 batches
        # but easier to just not trust per-aug meta; keep train meta for originals and counts only
    else:
        aug_sp, aug_y = tr_sp_n, tr_y
        aug_meta = list(tr_m)

    return {
        'train': {'spikes': aug_sp, 'labels': np.asarray(aug_y)},
        'val': {'spikes': va_sp_n, 'labels': np.asarray(va_y)},
        'test': {'spikes': te_sp_n, 'labels': np.asarray(te_y)},
        'forests': {'train': tr_f, 'val': va_f, 'test': te_f},
        'meta': {'train': tr_m, 'val': va_m, 'test': te_m},
        'masks': {'train': train_mask, 'val': val_mask, 'test': test_mask},
        'metadata': {
            'total_original': int(len(encoded['labels'])),
            'total_train': int(len(aug_y)),
            'total_val': int(len(va_y)),
            'total_test': int(len(te_y)),
            'class_names': CLASS_NAMES,
            'n_frames': int(encoded['spikes'].shape[1]),
            'n_neurons': int(encoded['spikes'].shape[2]),
            'normalization_enabled': bool(normalize),
            'augmentation_enabled': bool(augment),
            'spike_gain': encoded.get('gain'),
        }
    }


def assert_no_recording_overlap(split:Dict):
    # check real recording_ids do not cross train/val/test
    def ids(part):
        return {m['recording_id'] for m in split['meta'][part] if m.get('is_real') and m.get('recording_id')}
    tr,va,te = ids('train'), ids('val'), ids('test')
    inter = {'train&val': tr&va, 'train&test': tr&te, 'val&test': va&te}
    bad = {k:v for k,v in inter.items() if v}
    if bad:
        raise RuntimeError(f'recording overlap: { {k:len(v) for k,v in bad.items()} }')
    return {k:len(v) for k,v in inter.items()}


def class_counts(labels:Sequence[int]):
    labels=np.asarray(labels)
    return {name:int(np.sum(labels==i)) for i,name in enumerate(CLASS_NAMES)}


def split_composition(split:Dict):
    out={}
    for part in ['train','val','test']:
        m=split['meta'][part]
        real=[x for x in m if x.get('is_real')]
        synth=[x for x in m if not x.get('is_real')]
        by_ds={}
        for x in real:
            ds=x['source'].split(':')[0]
            by_ds.setdefault(ds,0); by_ds[ds]+=1
        out[part]={'n':len(m),'n_real':len(real),'n_synth':len(synth),'by_dataset':by_ds,'by_class':class_counts([x['label'] for x in m])}
    return out

# ---------- alert scoring ----------

def alert_metrics(probs: np.ndarray, labels: np.ndarray, meta: List[Dict], thresholds: Dict[int,float], default_thr:float=0.85):
    # probs (N,C), labels (N,)
    preds = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    n=len(labels)
    out={}
    alerts_total=0; false_alerts_total=0
    for c,name in enumerate(CLASS_NAMES):
        # alert when predicted class == c and confidence > threshold for c
        thr = thresholds.get(c, default_thr)
        alert_mask = (preds==c) & (conf>thr)
        alerts = int(alert_mask.sum())
        # false alert: alert fired for class c but true label != c
        false_alerts = int(((preds==c) & (conf>thr) & (labels!=c)).sum())
        # true alerts for that class: predicted c, confident, and true is c
        true_alerts = int(((preds==c) & (conf>thr) & (labels==c)).sum())
        # also report recall in terms of alerts? task says "alerts per class..." and "gunshot recall 9.4% is really alert rate"
        support = int((labels==c).sum())
        out[name]={'threshold':float(thr),'alerts':alerts,'false_alerts':false_alerts,'true_alerts':true_alerts,'support':support,
                   'alert_rate_over_support': (true_alerts/support if support else None)}
        alerts_total+=alerts; false_alerts_total+=false_alerts
    out['_total']={'alerts':alerts_total,'false_alerts':false_alerts_total}
    return out


def per_dataset_alerts(probs, labels, meta, thresholds, default_thr=0.85):
    # group real by dataset
    ds_map={}
    for i,m in enumerate(meta):
        ds = 'synthetic' if not m.get('is_real') else m['source'].split(':')[0]
        ds_map.setdefault(ds,[]).append(i)
    res={}
    for ds, idxs in ds_map.items():
        idx=np.array(idxs)
        res[ds]=alert_metrics(probs[idx], labels[idx], [meta[i] for i in idxs], thresholds, default_thr)
    return res


def compute_full_metrics(model: SpikingNetwork, split_part:Dict, meta:List[Dict], base_cfg:EcoSentryConfig) -> Dict:
    spikes=split_part['spikes']; labels=np.asarray(split_part['labels'])
    if len(labels)==0:
        return {'n':0}
    ev = evaluate(model, spikes, labels)
    probs = softmax(model.predict_logits(spikes)) if hasattr(model,'predict_logits') else ev['probabilities']
    # but evaluate already computed probs/preds; recompute cleanly
    logits = []
    for start in range(0,len(labels),32):
        logits.append(model.predict_logits(spikes[start:start+32]))
    logits=np.concatenate(logits,axis=0)
    probs = np.exp(logits - logits.max(axis=1,keepdims=True)); probs = probs/probs.sum(axis=1,keepdims=True)
    preds = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    # per-class metrics
    per_class={}
    for c,name in enumerate(CLASS_NAMES):
        tp=int(((preds==c)&(labels==c)).sum())
        fp=int(((preds==c)&(labels!=c)).sum())
        fn=int(((preds!=c)&(labels==c)).sum())
        support=int((labels==c).sum())
        prec=tp/(tp+fp) if (tp+fp) else 0.0
        rec=tp/support if support else 0.0
        f1=2*prec*rec/(prec+rec) if (prec+rec) else 0.0
        per_class[name]={'precision':prec,'recall':rec,'f1':f1,'support':support,'tp':tp,'fp':fp,'fn':fn}
    cm = np.zeros((len(CLASS_NAMES),len(CLASS_NAMES)), dtype=int)
    for t,p in zip(labels,preds): cm[int(t),int(p)]+=1
    macro_f1 = float(np.mean([v['f1'] for v in per_class.values()]))
    thresholds = base_cfg.inference.class_thresholds
    default_thr = base_cfg.inference.default_threshold
    alerts = alert_metrics(probs, labels, meta, thresholds, default_thr)
    alerts_by_ds = per_dataset_alerts(probs, labels, meta, thresholds, default_thr)
    # per-clip predictions
    clips=[]
    for i,m in enumerate(meta):
        clips.append({
            'key': sample_key(SynthSample(np.zeros(1), m['label'], 'mixed', m['source'], 16000, m.get('is_real',False), m.get('fold'), m.get('recording_id'))),
            'source':m['source'],'recording_id':m.get('recording_id'),'fold':m.get('fold'),'is_real':bool(m.get('is_real')),
            'true_label':int(labels[i]),'true_name':CLASS_NAMES[int(labels[i])],
            'pred_label':int(preds[i]),'pred_name':CLASS_NAMES[int(preds[i])],
            'confidence':float(conf[i]),'probs':{CLASS_NAMES[j]:float(probs[i,j]) for j in range(len(CLASS_NAMES))},
            'alert':bool((preds[i]==preds[i]) and (conf[i] > thresholds.get(int(preds[i]), default_thr)) and (int(preds[i]) in (0,1)))
        })
    # real-only / synth-only / per-dataset breakdown
    def subset_metrics(mask, name):
        idx=np.where(mask)[0]
        if len(idx)==0: return {'n':0}
        sub_probs=probs[idx]; sub_labels=labels[idx]; sub_preds=preds[idx]
        sub_cm=np.zeros((len(CLASS_NAMES),len(CLASS_NAMES)),dtype=int)
        for t,p in zip(sub_labels,sub_preds): sub_cm[int(t),int(p)]+=1
        sub_pc={}
        for c,cn in enumerate(CLASS_NAMES):
            tp=int(((sub_preds==c)&(sub_labels==c)).sum()); fp=int(((sub_preds==c)&(sub_labels!=c)).sum()); fn=int(((sub_preds!=c)&(sub_labels==c)).sum())
            support=int((sub_labels==c).sum()); prec=tp/(tp+fp) if (tp+fp) else 0.0; rec=tp/support if support else 0.0
            f1=2*prec*rec/(prec+rec) if (prec+rec) else 0.0
            sub_pc[cn]={'precision':prec,'recall':rec,'f1':f1,'support':support,'tp':tp,'fp':fp,'fn':fn}
        return {'n':int(len(idx)),'accuracy':float((sub_preds==sub_labels).mean()),'macro_f1':float(np.mean([v['f1'] for v in sub_pc.values()])),
                'confusion_matrix':sub_cm.tolist(),'per_class':sub_pc,
                'alerts':alert_metrics(sub_probs,sub_labels,[meta[i] for i in idx], thresholds, default_thr)}
    is_real=np.array([bool(m.get('is_real')) for m in meta])
    is_synth=~is_real
    breakdown={'real_combined':subset_metrics(is_real,'real'), 'synthetic':subset_metrics(is_synth,'synthetic'), 'by_dataset':{}}
    for ds in sorted(set(('synthetic' if not m.get('is_real') else m['source'].split(':')[0]) for m in meta)):
        mask=np.array([(('synthetic' if not m.get('is_real') else m['source'].split(':')[0])==ds) for m in meta])
        breakdown['by_dataset'][ds]=subset_metrics(mask,ds)
    return {
        'n':int(len(labels)),'accuracy':float((preds==labels).mean()),'macro_f1':macro_f1,
        'confusion_matrix':cm.tolist(),'per_class':per_class,'alerts':alerts,'alerts_by_dataset':alerts_by_ds,
        'breakdown':breakdown,'clips':clips
    }


# ---------- model/scoring wrappers ----------

def train_one(split:Dict, base_cfg:EcoSentryConfig, snn_cfg:SNNConfig, out_dir:Path, seed:int, normalize_train_for_density:bool,
              resume:bool=True) -> Dict:
    out_dir=Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    result_path=out_dir/'result.json'
    if result_path.exists():
        return load_json(result_path)
    t0=time.time()
    model, history = train_snn(split['train']['spikes'], split['train']['labels'], split['val']['spikes'], split['val']['labels'],
                               snn_cfg, verbose=True, log_every=5, checkpoint_path=out_dir/'checkpoint.npz', resume=resume)
    train_seconds=time.time()-t0
    model_path = out_dir/'model.npz'
    model.save(model_path)
    # save per-split predictions
    res = {
        'status':'ok','seed':seed,'train_seconds':train_seconds,'epochs_run':history.epochs_run,'best_epoch':history.best_epoch,
        'best_val_loss':history.best_val_loss,'val_accuracy_history_last':history.val_accuracies[-1] if history.val_accuracies else None,
        'n_train':int(len(split['train']['labels'])),'n_val':int(len(split['val']['labels'])),'n_test':int(len(split['test']['labels'])),
        'model_path':str(model_path),
    }
    # evaluate on val and test
    val_metrics = compute_full_metrics(model, split['val'], split['meta']['val'], base_cfg)
    test_metrics = compute_full_metrics(model, split['test'], split['meta']['test'], base_cfg)
    # drop clips from embedded metrics to keep result.json smallish? keep them (needed) but also save separately
    save_json(out_dir/'val_predictions.json', {'clips':val_metrics['clips']})
    save_json(out_dir/'test_predictions.json', {'clips':test_metrics['clips']})
    # strip clips for summary
    def strip(m):
        m=dict(m); m.pop('clips',None); return m
    res['val']=strip(val_metrics)
    res['test']=strip(test_metrics)
    res['meta']={'normalization_enabled':split['metadata']['normalization_enabled'],'augmentation_enabled':split['metadata']['augmentation_enabled'],
                 'spike_gain':split['metadata'].get('spike_gain')}
    save_json(result_path, res)
    # also save history
    save_json(out_dir/'history.json', history.to_dict())
    return res


def score_model_on_split(model_path:Path, split:Dict, base_cfg:EcoSentryConfig, out_dir:Path, name:str) -> Dict:
    out_dir=Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rp=out_dir/f'{name}_result.json'
    if rp.exists(): return load_json(rp)
    model=SpikingNetwork.load(model_path)
    metrics=compute_full_metrics(model, split['test'], split['meta']['test'], base_cfg)
    save_json(out_dir/f'{name}_test_predictions.json', {'clips':metrics['clips']})
    m=dict(metrics); m.pop('clips',None)
    res={'status':'ok','model_path':str(model_path),'test':m}
    save_json(rp,res)
    return res


def aggregate_fold_results(fold_results:List[Dict], key='test') -> Dict:
    # aggregate numeric metrics across folds
    def mean_std(vals):
        vals=[v for v in vals if v is not None]
        if not vals: return {'mean':None,'std':None,'n':0}
        if len(vals)==1: return {'mean':float(vals[0]),'std':0.0,'n':1}
        return {'mean':float(np.mean(vals)),'std':float(np.std(vals,ddof=1)),'n':len(vals)}
    agg={}
    agg['n_folds']=len(fold_results)
    agg['accuracy']=mean_std([r[key]['accuracy'] for r in fold_results if r.get(key)])
    agg['macro_f1']=mean_std([r[key]['macro_f1'] for r in fold_results if r.get(key)])
    # per class
    per_class={}
    for name in CLASS_NAMES:
        per_class[name]={
            'precision':mean_std([r[key]['per_class'][name]['precision'] for r in fold_results if r.get(key)]),
            'recall':mean_std([r[key]['per_class'][name]['recall'] for r in fold_results if r.get(key)]),
            'f1':mean_std([r[key]['per_class'][name]['f1'] for r in fold_results if r.get(key)]),
            'support_total':int(sum(r[key]['per_class'][name]['support'] for r in fold_results if r.get(key))),
        }
    agg['per_class']=per_class
    # alerts
    alerts={}
    for name in CLASS_NAMES:
        alerts[name]={
            'alerts_total':int(sum(r[key]['alerts'][name]['alerts'] for r in fold_results if r.get(key))),
            'false_alerts_total':int(sum(r[key]['alerts'][name]['false_alerts'] for r in fold_results if r.get(key))),
            'true_alerts_total':int(sum(r[key]['alerts'][name]['true_alerts'] for r in fold_results if r.get(key))),
            'support_total':int(sum(r[key]['alerts'][name]['support'] for r in fold_results if r.get(key))),
        }
    agg['alerts']=alerts
    # per-dataset breakdown
    ds_names=sorted({ds for r in fold_results if r.get(key) for ds in r[key]['breakdown']['by_dataset'].keys()})
    by_ds={}
    for ds in ds_names:
        vals=[r[key]['breakdown']['by_dataset'][ds] for r in fold_results if r.get(key) and ds in r[key]['breakdown']['by_dataset']]
        by_ds[ds]={
            'accuracy':mean_std([v['accuracy'] for v in vals if v.get('n',0)>0]),
            'macro_f1':mean_std([v['macro_f1'] for v in vals if v.get('n',0)>0]),
            'n_total':int(sum(v.get('n',0) for v in vals)),
            'per_class':{cn:{
                'recall':mean_std([v['per_class'][cn]['recall'] for v in vals if v.get('n',0)>0 and v['per_class'][cn]['support']>0]),
                'support_total':int(sum(v['per_class'][cn]['support'] for v in vals if v.get('n',0)>0)),
            } for cn in CLASS_NAMES},
            'alerts':{cn:{
                'alerts_total':int(sum(v['alerts'][cn]['alerts'] for v in vals if v.get('n',0)>0)),
                'false_alerts_total':int(sum(v['alerts'][cn]['false_alerts'] for v in vals if v.get('n',0)>0)),
                'true_alerts_total':int(sum(v['alerts'][cn]['true_alerts'] for v in vals if v.get('n',0)>0)),
                'support_total':int(sum(v['alerts'][cn]['support'] for v in vals if v.get('n',0)>0)),
            } for cn in CLASS_NAMES}
        }
    agg['by_dataset']=by_ds
    return agg


# ---------- experiment runners ----------

def make_snn_cfg(seed:int, epochs:int, n_classes:int=4) -> SNNConfig:
    return SNNConfig(seed=seed, epochs=epochs, n_classes=n_classes)


def prepare_real_datasets(esc50_root:Path, us8k_root:Path, fsc22_root:Path, us8k_cap:int, fsc22_cap:Optional[int], seed_sel:int=42):
    esc, esc_counts = load_esc50_corpus(esc50_root)
    us_raw, us_counts, us_skipped = load_urbansound8k_corpus(us8k_root, max_per_category=None)
    fsc_raw, fsc_counts, fsc_skipped = load_fsc22_corpus(fsc22_root, max_per_category=None)
    # assign deterministic FSC folds by recording group
    assign_fsc22_folds(fsc_raw, n_folds=5, seed=seed_sel)
    # cap evenly across folds
    us, us_cap_report = cap_us8k_even(us_raw, cap_per_category=us8k_cap, seed=seed_sel)
    if fsc22_cap is None:
        fsc = fsc_raw
        fsc_cap_report = {'uncapped':True}
    else:
        fsc, fsc_cap_report = cap_fsc22_even(fsc_raw, cap_per_category=fsc22_cap, seed=seed_sel)
    manifest = {
        'esc50':{'n':len(esc),'by_category':esc_counts,'folds':{str(f):sum(1 for s in esc if s.fold==f) for f in range(1,6)}},
        'us8k':{'n_raw':len(us_raw),'n_selected':len(us),'raw_by_category':us_counts,'skipped':len(us_skipped),'cap_per_category':us8k_cap,'cap_report':us_cap_report,
                'folds_selected':{str(f):sum(1 for s in us if s.fold==f) for f in range(1,11)},
                'folds_selected_by_class':{cn:{str(f):sum(1 for s in us if s.fold==f and s.label==CLASS_IDS[cn]) for f in range(1,11)} for cn in CLASS_NAMES}},
        'fsc22':{'n_raw':len(fsc_raw),'n_selected':len(fsc),'raw_by_category':fsc_counts,'skipped':len(fsc_skipped),'cap_per_category':fsc22_cap,'cap_report':fsc_cap_report,
                 'fold_assignment':'deterministic round-robin by recording_id within class, seed=42, n_folds=5',
                 'folds_selected':{str(f):sum(1 for s in fsc if s.fold==f) for f in range(1,6)},
                 'folds_selected_by_class':{cn:{str(f):sum(1 for s in fsc if s.fold==f and s.label==CLASS_IDS[cn]) for f in range(1,6)} for cn in CLASS_NAMES},
                 'recording_id_unique_chainsaw':len({s.recording_id for s in fsc if s.label==CLASS_IDS['chainsaw']}),
                 'recording_id_unique_gunshot':len({s.recording_id for s in fsc if s.label==CLASS_IDS['gunshot']})},
    }
    return {'esc':esc,'us':us,'fsc':fsc,'manifest':manifest}


def calib_indices_for(samples:List[SynthSample], test_mask:np.ndarray, val_mask:np.ndarray, max_n:int=12)->List[int]:
    # calibration from training pool only (exclude test/val)
    pool=[i for i in range(len(samples)) if not test_mask[i] and not val_mask[i]]
    if not pool:
        pool=[i for i in range(len(samples)) if not test_mask[i]]
    rng=np.random.default_rng(42)
    if len(pool)>max_n:
        return [int(x) for x in rng.choice(pool,size=max_n,replace=False)]
    return pool

def run_exp2(real, base_cfg, dataset_cfg, out_root:Path, arm:str, n_runs:int=5):
    # EXP-2: synthetic 600 + ESC-50 + FSC-22, 120 epochs, k=1..5
    exp_name=f'exp2_arm_{arm.lower()}'
    out=out_root/exp_name; out.mkdir(parents=True, exist_ok=True)
    fold_results=[]
    for k in range(1,n_runs+1):
        run_dir=out/f'run_{k}'
        rp=run_dir/'result.json'
        if rp.exists():
            fold_results.append(load_json(rp)); print(f'{exp_name} run {k} exists, skipping'); continue
        seed=41+k
        print(f'=== {exp_name} run {k} seed={seed} ===')
        set_global_seed(seed)
        synth = build_corpus(dataset_cfg, duration_s=10.0, sr=base_cfg.audio.sample_rate, seed=seed, n_samples=600)
        samples = list(synth) + list(real['esc']) + list(real['fsc'])
        esc_test=fold_for_run(k,5); esc_val=next_fold(esc_test,5)
        fsc_folds=5
        fsc_test=fold_for_run(k,fsc_folds); fsc_val=next_fold(fsc_test,fsc_folds)
        # build masks on sample metadata for calib selection
        test_mask_pre=np.array([ (s.is_real and s.source.startswith('ESC-50:') and s.fold==esc_test) or
                             (s.is_real and s.source.startswith('FSC22:') and s.fold==fsc_test) for s in samples])
        val_mask_pre=np.array([ (s.is_real and s.source.startswith('ESC-50:') and s.fold==esc_val) or
                            (s.is_real and s.source.startswith('FSC22:') and s.fold==fsc_val) for s in samples])
        synth_idx=[i for i,sm in enumerate(samples) if not sm.is_real]
        rng=np.random.default_rng(seed); perm=np.array(synth_idx); rng.shuffle(perm)
        n=len(perm); ntr=int(round(n*dataset_cfg.train_ratio)); nva=int(round(n*dataset_cfg.val_ratio))
        synth_val=set(perm[ntr:ntr+nva].tolist()); synth_test=set(perm[ntr+nva:].tolist())
        for i in synth_idx:
            if i in synth_val: val_mask_pre[i]=True
            if i in synth_test: test_mask_pre[i]=True
        calib=calib_indices_for(samples,test_mask_pre,val_mask_pre)
        encoded = encode_samples(samples, base_cfg, n_frames=dataset_cfg.n_frames, target_rate=dataset_cfg.target_firing_rate,
                                 use_bandpass=(arm!='V4'), verbose=True, calib_indices=calib)
        meta=encoded['meta']
        test_mask=test_mask_pre
        val_mask=val_mask_pre
        split=build_split(encoded, test_mask, val_mask, dataset_cfg, normalize=(arm=='B'), augment=True, seed=seed)
        overlap=assert_no_recording_overlap(split)
        comp=split_composition(split)
        snn_cfg=make_snn_cfg(seed=seed, epochs=120)
        res=train_one(split, base_cfg, snn_cfg, run_dir, seed=seed, normalize_train_for_density=(arm=='B'))
        res['run']=k; res['seed']=seed; res['esc_test_fold']=esc_test; res['esc_val_fold']=esc_val
        res['fsc_test_fold']=fsc_test; res['fsc_val_fold']=fsc_val; res['split_composition']=comp; res['overlap_check']=overlap
        save_json(rp,res)
        fold_results.append(res)
        save_json(out/'summary_partial.json', {'exp':exp_name,'completed_runs':len(fold_results),'aggregate':aggregate_fold_results(fold_results)})
    summary={'exp':exp_name,'arm':arm,'n_runs':n_runs,'aggregate':aggregate_fold_results(fold_results),'runs':[{'run':r['run'],'seed':r['seed'],'test_accuracy':r['test']['accuracy'],'test_macro_f1':r['test']['macro_f1']} for r in fold_results]}
    save_json(out/'summary.json', summary)
    return summary


def run_exp4(real, base_cfg, dataset_cfg, out_root:Path, arm:str, n_runs:int=10):
    exp_name=f'exp4_arm_{arm.lower()}'
    out=out_root/exp_name; out.mkdir(parents=True, exist_ok=True)
    fold_results=[]
    for k in range(1,n_runs+1):
        run_dir=out/f'run_{k}'
        rp=run_dir/'result.json'
        if rp.exists():
            fold_results.append(load_json(rp)); print(f'{exp_name} run {k} exists, skipping'); continue
        seed=41+k
        print(f'=== {exp_name} run {k} seed={seed} ===')
        set_global_seed(seed)
        synth = build_corpus(dataset_cfg, duration_s=10.0, sr=base_cfg.audio.sample_rate, seed=seed, n_samples=600)
        samples = list(synth) + list(real['esc']) + list(real['us']) + list(real['fsc'])
        us_test=fold_for_run(k,10); us_val=next_fold(us_test,10)
        esc_test=fold_for_run(k,5); esc_val=next_fold(esc_test,5)
        fsc_test=fold_for_run(k,5); fsc_val=next_fold(fsc_test,5)
        test_mask_pre=np.array([(s.is_real and s.source.startswith('UrbanSound8K:') and s.fold==us_test) or (s.is_real and s.source.startswith('ESC-50:') and s.fold==esc_test) or (s.is_real and s.source.startswith('FSC22:') and s.fold==fsc_test) for s in samples])
        val_mask_pre=np.array([(s.is_real and s.source.startswith('UrbanSound8K:') and s.fold==us_val) or (s.is_real and s.source.startswith('ESC-50:') and s.fold==esc_val) or (s.is_real and s.source.startswith('FSC22:') and s.fold==fsc_val) for s in samples])
        synth_idx=[i for i,sm in enumerate(samples) if not sm.is_real]
        rng=np.random.default_rng(seed); perm=np.array(synth_idx); rng.shuffle(perm)
        n=len(perm); ntr=int(round(n*dataset_cfg.train_ratio)); nva=int(round(n*dataset_cfg.val_ratio))
        synth_val=set(perm[ntr:ntr+nva].tolist()); synth_test=set(perm[ntr+nva:].tolist())
        for i in synth_idx:
            if i in synth_val: val_mask_pre[i]=True
            if i in synth_test: test_mask_pre[i]=True
        calib=calib_indices_for(samples,test_mask_pre,val_mask_pre)
        encoded = encode_samples(samples, base_cfg, n_frames=dataset_cfg.n_frames, target_rate=dataset_cfg.target_firing_rate,
                                 use_bandpass=(arm!='V4'), verbose=True, calib_indices=calib)
        meta=encoded['meta']
        test_mask=test_mask_pre; val_mask=val_mask_pre
        normalize=(arm=='B' or arm=='V5')
        augment=(arm!='V3')
        split=build_split(encoded, test_mask, val_mask, dataset_cfg, normalize=normalize, augment=augment, seed=seed)
        overlap=assert_no_recording_overlap(split)
        comp=split_composition(split)
        snn_cfg=make_snn_cfg(seed=seed, epochs=60)
        res=train_one(split, base_cfg, snn_cfg, run_dir, seed=seed, normalize_train_for_density=normalize)
        res['run']=k; res['seed']=seed; res['us_test_fold']=us_test; res['us_val_fold']=us_val
        res['esc_test_fold']=esc_test; res['esc_val_fold']=esc_val; res['fsc_test_fold']=fsc_test; res['fsc_val_fold']=fsc_val
        res['split_composition']=comp; res['overlap_check']=overlap
        # Arm B: also score with/without forced density on test clips
        if arm=='B':
            # score original model on test split WITH forced density (already is) and WITHOUT
            # model was trained with density; test_metrics already reflect normalized test. Also score non-normalized test.
            split_nonorm=build_split(encoded, test_mask, val_mask, dataset_cfg, normalize=False, augment=augment, seed=seed)
            model=SpikingNetwork.load(run_dir/'model.npz')
            test_nonorm=compute_full_metrics(model, split_nonorm['test'], split_nonorm['meta']['test'], base_cfg)
            save_json(run_dir/'test_predictions_no_norm.json', {'clips':test_nonorm['clips']})
            tn=dict(test_nonorm); tn.pop('clips',None)
            res['test_scored_without_normalization']=tn
        save_json(rp,res)
        fold_results.append(res)
        save_json(out/'summary_partial.json', {'exp':exp_name,'completed_runs':len(fold_results),'aggregate':aggregate_fold_results(fold_results)})
    summary={'exp':exp_name,'arm':arm,'n_runs':n_runs,'aggregate':aggregate_fold_results(fold_results),'runs':[{'run':r['run'],'seed':r['seed'],'test_accuracy':r['test']['accuracy'],'test_macro_f1':r['test']['macro_f1']} for r in fold_results]}
    save_json(out/'summary.json', summary)
    return summary


def run_exp5(real, base_cfg, dataset_cfg, out_root:Path, arm:str, n_runs:int=5):
    exp_name=f'exp5_arm_{arm.lower()}'
    out=out_root/exp_name; out.mkdir(parents=True, exist_ok=True)
    fold_results=[]
    for k in range(1,n_runs+1):
        run_dir=out/f'run_{k}'
        rp=run_dir/'result.json'
        if rp.exists():
            fold_results.append(load_json(rp)); print(f'{exp_name} run {k} exists, skipping'); continue
        seed=41+k
        print(f'=== {exp_name} run {k} seed={seed} ===')
        set_global_seed(seed)
        synth = build_corpus(dataset_cfg, duration_s=10.0, sr=base_cfg.audio.sample_rate, seed=seed, n_samples=1200)
        samples = list(synth) + list(real['esc']) + list(real['us']) + list(real['fsc'])
        us_test=two_fold_slice(k,10); us_val=[next_fold(us_test[-1],10)]
        esc_test=[fold_for_run(k,5)]; esc_val=[next_fold(esc_test[0],5)]
        fsc_test=two_fold_slice(k,5); fsc_val=[next_fold(fsc_test[-1],5)]
        test_mask_pre=np.array([(s.is_real and s.source.startswith('UrbanSound8K:') and s.fold in us_test) or (s.is_real and s.source.startswith('ESC-50:') and s.fold in esc_test) or (s.is_real and s.source.startswith('FSC22:') and s.fold in fsc_test) for s in samples])
        val_mask_pre=np.array([(s.is_real and s.source.startswith('UrbanSound8K:') and s.fold in us_val) or (s.is_real and s.source.startswith('ESC-50:') and s.fold in esc_val) or (s.is_real and s.source.startswith('FSC22:') and s.fold in fsc_val) for s in samples])
        synth_idx=[i for i,sm in enumerate(samples) if not sm.is_real]
        rng=np.random.default_rng(seed); perm=np.array(synth_idx); rng.shuffle(perm)
        n=len(perm); ntr=int(round(n*dataset_cfg.train_ratio)); nva=int(round(n*dataset_cfg.val_ratio))
        synth_val=set(perm[ntr:ntr+nva].tolist()); synth_test=set(perm[ntr+nva:].tolist())
        for i in synth_idx:
            if i in synth_val: val_mask_pre[i]=True
            if i in synth_test: test_mask_pre[i]=True
        calib=calib_indices_for(samples,test_mask_pre,val_mask_pre)
        encoded = encode_samples(samples, base_cfg, n_frames=dataset_cfg.n_frames, target_rate=dataset_cfg.target_firing_rate,
                                 use_bandpass=True, verbose=True, calib_indices=calib)
        meta=encoded['meta']
        test_mask=test_mask_pre; val_mask=val_mask_pre
        normalize=(arm=='B')
        split=build_split(encoded, test_mask, val_mask, dataset_cfg, normalize=normalize, augment=True, seed=seed)
        overlap=assert_no_recording_overlap(split)
        comp=split_composition(split)
        snn_cfg=make_snn_cfg(seed=seed, epochs=120)
        res=train_one(split, base_cfg, snn_cfg, run_dir, seed=seed, normalize_train_for_density=normalize)
        res['run']=k; res['seed']=seed; res['us_test_folds']=us_test; res['us_val_folds']=us_val
        res['esc_test_folds']=esc_test; res['esc_val_folds']=esc_val; res['fsc_test_folds']=fsc_test; res['fsc_val_folds']=fsc_val
        res['split_composition']=comp; res['overlap_check']=overlap
        res['protocol_note']='Non-standard: US8K uses 2 folds for test (2k-1,2k) per run; FSC22 uses 2-fold slice wrapped around 5 folds. Not official 1-fold-out US8K protocol.'
        save_json(rp,res)
        fold_results.append(res)
        save_json(out/'summary_partial.json', {'exp':exp_name,'completed_runs':len(fold_results),'aggregate':aggregate_fold_results(fold_results)})
    summary={'exp':exp_name,'arm':arm,'n_runs':n_runs,'protocol_note':'Non-standard multi-fold test slices (US8K 2 folds/run, FSC22 2 folds/run wrapped).','aggregate':aggregate_fold_results(fold_results),'runs':[{'run':r['run'],'seed':r['seed'],'test_accuracy':r['test']['accuracy'],'test_macro_f1':r['test']['macro_f1']} for r in fold_results]}
    save_json(out/'summary.json', summary)
    return summary


def run_exp5_ablation_confirmations(real5, base_cfg, dataset_cfg, out_root:Path, results:Path, us8k_cap_exp5:int, fsc22_cap_exp5):
    base=load_json(out_root/'exp4_arm_a'/'summary.json')
    if not base: return {}
    bacc=base['aggregate']['accuracy']; bf1=base['aggregate']['macro_f1']; bgun=base['aggregate']['per_class']['gunshot']['recall']
    to_confirm=[]
    for variant,path in [('V1_no_synth',out_root/'exp4_v1_no_synth'/'summary.json'),('V2_synth_only',out_root/'exp4_v2_synth_only'/'summary.json'),('V3_no_aug',out_root/'exp4_v3_no_aug'/'summary.json'),('V4_no_bandpass',out_root/'exp4_v4_no_bandpass'/'summary.json'),('V5_forced_density',out_root/'exp4_arm_b'/'summary.json')]:
        s=load_json(path)
        if not s: continue
        a=s['aggregate']
        da=a['accuracy']['mean']-bacc['mean']; df=a['macro_f1']['mean']-bf1['mean']; dg=a['per_class']['gunshot']['recall']['mean']-bgun['mean']
        if abs(da)>(bacc['std'] or 0) or abs(df)>(bf1['std'] or 0) or abs(dg)>(bgun['std'] or 0):
            to_confirm.append(variant)
    confirmed={}
    if 'V5_forced_density' in to_confirm:
        s5b=load_json(out_root/'exp5_arm_b'/'summary.json')
        if s5b: confirmed['V5_forced_density']=s5b
    for variant in ['V1_no_synth','V2_synth_only']:
        if variant not in to_confirm: continue
        exp_name=f'exp5_{variant.lower()}'
        out=out_root/exp_name; out.mkdir(parents=True, exist_ok=True)
        fold_results=[]
        for k in range(1,6):
            run_dir=out/f'run_{k}'; rp=run_dir/'result.json'
            if rp.exists():
                fold_results.append(load_json(rp)); print(f'{exp_name} run {k} exists, skipping'); continue
            seed=41+k; print(f'=== {exp_name} run {k} seed={seed} ==='); set_global_seed(seed)
            if variant=='V1_no_synth':
                samples=list(real5['esc'])+list(real5['us'])+list(real5['fsc'])
            else:
                synth=build_corpus(dataset_cfg, duration_s=10.0, sr=base_cfg.audio.sample_rate, seed=seed, n_samples=1200)
                samples=list(synth)+list(real5['esc'])+list(real5['us'])+list(real5['fsc'])
            us_test=two_fold_slice(k,10); us_val=[next_fold(us_test[-1],10)]
            esc_test=[fold_for_run(k,5)]; esc_val=[next_fold(esc_test[0],5)]
            fsc_test=two_fold_slice(k,5); fsc_val=[next_fold(fsc_test[-1],5)]
            test_mask_pre=np.array([(sm.is_real and sm.source.startswith('UrbanSound8K:') and sm.fold in us_test) or (sm.is_real and sm.source.startswith('ESC-50:') and sm.fold in esc_test) or (sm.is_real and sm.source.startswith('FSC22:') and sm.fold in fsc_test) for sm in samples])
            val_mask_pre=np.array([(sm.is_real and sm.source.startswith('UrbanSound8K:') and sm.fold in us_val) or (sm.is_real and sm.source.startswith('ESC-50:') and sm.fold in esc_val) or (sm.is_real and sm.source.startswith('FSC22:') and sm.fold in fsc_val) for sm in samples])
            if variant=='V2_synth_only':
                synth_idx=[i for i,sm in enumerate(samples) if not sm.is_real]
                rngc=np.random.default_rng(42)
                calib=[int(x) for x in rngc.choice(synth_idx,size=min(12,len(synth_idx)),replace=False)]
            else:
                calib=calib_indices_for(samples,test_mask_pre,val_mask_pre)
            encoded=encode_samples(samples, base_cfg, n_frames=dataset_cfg.n_frames, target_rate=dataset_cfg.target_firing_rate,
                                   use_bandpass=True, verbose=True, calib_indices=calib)
            meta=encoded['meta']; test_mask=test_mask_pre; val_mask=val_mask_pre
            if variant=='V2_synth_only':
                synth_idx=[i for i,m in enumerate(meta) if not m['is_real']]
                rng=np.random.default_rng(seed); perm=np.array(synth_idx); rng.shuffle(perm)
                n=len(perm); ntr=int(round(n*dataset_cfg.train_ratio))
                synth_tr=set(perm[:ntr].tolist()); synth_va=set(perm[ntr:].tolist())
                val_mask=np.array([i in synth_va for i in range(len(meta))])
                train_mask=np.array([i in synth_tr for i in range(len(meta))])
                def take(mask):
                    return encoded['spikes'][mask], encoded['labels'][mask], encoded['forests'][mask], [m for m,mm in zip(meta, mask.tolist()) if mm]
                tr_sp,tr_y,tr_f,tr_m=take(train_mask)
                va_sp,va_y,va_f,va_m=take(val_mask)
                te_sp,te_y,te_f,te_m=take(test_mask)
                tr_sp_n=a3.apply_forest_normalization(tr_sp,tr_f,dataset_cfg,rng=np.random.default_rng(seed+10),enabled=False)
                va_sp_n=a3.apply_forest_normalization(va_sp,va_f,dataset_cfg,rng=np.random.default_rng(seed+20),enabled=False)
                te_sp_n=a3.apply_forest_normalization(te_sp,te_f,dataset_cfg,rng=np.random.default_rng(seed+30),enabled=False)
                aug_sp,aug_y=a3.create_augmented_dataset(tr_sp_n,tr_y,dataset_cfg) if len(tr_sp_n) else (tr_sp_n,tr_y)
                split={'train':{'spikes':aug_sp,'labels':np.asarray(aug_y)},'val':{'spikes':va_sp_n,'labels':np.asarray(va_y)},'test':{'spikes':te_sp_n,'labels':np.asarray(te_y)},
                       'forests':{'train':tr_f,'val':va_f,'test':te_f},'meta':{'train':tr_m,'val':va_m,'test':te_m},
                       'metadata':{'total_original':int(len(encoded['labels'])),'total_train':int(len(aug_y)),'total_val':int(len(va_y)),'total_test':int(len(te_y)),'class_names':CLASS_NAMES,'n_frames':int(encoded['spikes'].shape[1]),'n_neurons':int(encoded['spikes'].shape[2]),'normalization_enabled':False,'augmentation_enabled':True,'spike_gain':encoded.get('gain')}}
            else:
                split=build_split(encoded, test_mask, val_mask, dataset_cfg, normalize=False, augment=True, seed=seed)
            overlap=assert_no_recording_overlap(split)
            comp=split_composition(split)
            snn_cfg=make_snn_cfg(seed=seed, epochs=120)
            res=train_one(split, base_cfg, snn_cfg, run_dir, seed=seed, normalize_train_for_density=False)
            res['run']=k; res['seed']=seed; res['us_test_folds']=us_test; res['us_val_folds']=us_val
            res['esc_test_folds']=esc_test; res['esc_val_folds']=esc_val; res['fsc_test_folds']=fsc_test; res['fsc_val_folds']=fsc_val
            res['split_composition']=comp; res['overlap_check']=overlap
            res['protocol_note']='EXP-5 confirmation of EXP-4 ablation; non-standard multi-fold test slices (US8K 2 folds/run, FSC22 2 folds/run wrapped).'
            save_json(rp,res); fold_results.append(res)
            save_json(out/'summary_partial.json', {'exp':exp_name,'completed_runs':len(fold_results),'aggregate':aggregate_fold_results(fold_results)})
        summ={'exp':exp_name,'aggregate':aggregate_fold_results(fold_results),'runs':[{'run':r['run'],'test_accuracy':r['test']['accuracy'],'test_macro_f1':r['test']['macro_f1']} for r in fold_results]}
        save_json(out/'summary.json', summ)
        confirmed[variant]=summ
    if confirmed:
        lines=['','## EXP-5 confirmation of EXP-4 ablations (variants exceeding baseline std)','', '| variant | EXP-4 accuracy | EXP-5 confirmation accuracy | EXP-5 macro_f1 | EXP-5 gunshot_recall |','|---|---:|---:|---:|---:|']
        exp5_base=load_json(out_root/'exp5_arm_a'/'summary.json')
        for variant,s in confirmed.items():
            a=s['aggregate']
            lines.append(f"| {variant} | see above | {fmt_mean_std(a['accuracy'])} | {fmt_mean_std(a['macro_f1'])} | {fmt_mean_std(a['per_class']['gunshot']['recall'])} |")
            if variant in ('V1_no_synth','V2_synth_only') and exp5_base:
                eb=exp5_base['aggregate']; da=a['accuracy']['mean']-eb['accuracy']['mean']; df=a['macro_f1']['mean']-eb['macro_f1']['mean']; dg=a['per_class']['gunshot']['recall']['mean']-eb['per_class']['gunshot']['recall']['mean']
                lines.append(f"| {variant} vs EXP-5 Arm A | — | {da*100:+.2f}pp | {df*100:+.2f}pp | {dg*100:+.2f}pp |")
        lines += ['','V5 forced density on EXP-5 reuses EXP-5 Arm B (no retraining).','']
        ab_path=results/'08_ablation.md'
        ab_text=ab_path.read_text() if ab_path.exists() else ''
        marker='## EXP-5 confirmation of EXP-4 ablations'
        if marker in ab_text:
            ab_text=ab_text.split(marker)[0].rstrip()+'\n'
        ab_path.write_text(ab_text+'\n'.join(lines)+'\n')
    return confirmed

# ---------- synthetic-only / zero-shot ----------

def run_synthetic_only(base_cfg, dataset_cfg, out_root:Path, normalize:bool, seed:int=42):
    tag = 'norm' if normalize else 'nonorm'
    out=out_root/f'synthetic_only_{tag}_seed{seed}'; out.mkdir(parents=True, exist_ok=True)
    rp=out/'result.json'
    if rp.exists(): return load_json(rp)
    set_global_seed(seed)
    synth = build_corpus(dataset_cfg, duration_s=10.0, sr=base_cfg.audio.sample_rate, seed=seed, n_samples=600)
    samples=list(synth)
    encoded=encode_samples(samples, base_cfg, n_frames=dataset_cfg.n_frames, target_rate=dataset_cfg.target_firing_rate, verbose=True)
    meta=encoded['meta']
    # split synthetic by seed
    idx=np.arange(len(meta)); rng=np.random.default_rng(seed); rng.shuffle(idx)
    n=len(idx); ntr=int(round(n*dataset_cfg.train_ratio)); nva=int(round(n*dataset_cfg.val_ratio))
    tr=set(idx[:ntr]); va=set(idx[ntr:ntr+nva]); te=set(idx[ntr+nva:])
    test_mask=np.array([i in te for i in range(n)])
    val_mask=np.array([i in va for i in range(n)])
    split=build_split(encoded, test_mask, val_mask, dataset_cfg, normalize=normalize, augment=True, seed=seed)
    snn_cfg=make_snn_cfg(seed=seed, epochs=120)
    res=train_one(split, base_cfg, snn_cfg, out, seed=seed, normalize_train_for_density=normalize)
    save_json(rp,res)
    return res


def run_zero_shot(model_path:Path, samples:List[SynthSample], base_cfg, dataset_cfg, out_path:Path, use_bandpass:bool=True, name:str='zero_shot'):
    if out_path.exists(): return load_json(out_path)
    model=SpikingNetwork.load(model_path)
    encoded=encode_samples(samples, base_cfg, n_frames=dataset_cfg.n_frames, target_rate=dataset_cfg.target_firing_rate, use_bandpass=use_bandpass, verbose=True)
    # score as "test" split
    split={'test':{'spikes':encoded['spikes'],'labels':encoded['labels']}, 'meta':{'test':encoded['meta']}}
    metrics=compute_full_metrics(model, split['test'], split['meta']['test'], base_cfg)
    save_json(out_path.with_name(out_path.stem+'_predictions.json'), {'clips':metrics['clips']})
    m=dict(metrics); m.pop('clips',None)
    res={'name':name,'n':len(samples),'model_path':str(model_path),'test':m}
    save_json(out_path,res)
    return res


# ---------- ablations ----------

def run_ablation_v1_v2(real, base_cfg, dataset_cfg, out_root:Path):
    # V1: no synthetic (real only), V2: synthetic only train, test on real folds
    results={}
    for variant in ['V1_no_synth','V2_synth_only']:
        exp_name=f'exp4_{variant.lower()}'
        out=out_root/exp_name; out.mkdir(parents=True, exist_ok=True)
        fold_results=[]
        for k in range(1,11):
            run_dir=out/f'run_{k}'; rp=run_dir/'result.json'
            if rp.exists(): fold_results.append(load_json(rp)); continue
            seed=41+k; print(f'=== {exp_name} run {k} seed={seed} ==='); set_global_seed(seed)
            synth = build_corpus(dataset_cfg, duration_s=10.0, sr=base_cfg.audio.sample_rate, seed=seed, n_samples=600)
            samples_all = list(synth) + list(real['esc']) + list(real['us']) + list(real['fsc'])
            # determine fold masks based on real folds (same as EXP4)
            # we need encoded for the selected set
            us_test=fold_for_run(k,10); us_val=next_fold(us_test,10)
            esc_test=fold_for_run(k,5); esc_val=next_fold(esc_test,5)
            fsc_test=fold_for_run(k,5); fsc_val=next_fold(fsc_test,5)
            if variant=='V1_no_synth':
                samples = list(real['esc']) + list(real['us']) + list(real['fsc'])
            else:
                samples = list(synth) + list(real['esc']) + list(real['us']) + list(real['fsc'])
            test_mask_pre=np.array([(sm.is_real and sm.source.startswith('UrbanSound8K:') and sm.fold==us_test) or (sm.is_real and sm.source.startswith('ESC-50:') and sm.fold==esc_test) or (sm.is_real and sm.source.startswith('FSC22:') and sm.fold==fsc_test) for sm in samples])
            val_mask_pre=np.array([(sm.is_real and sm.source.startswith('UrbanSound8K:') and sm.fold==us_val) or (sm.is_real and sm.source.startswith('ESC-50:') and sm.fold==esc_val) or (sm.is_real and sm.source.startswith('FSC22:') and sm.fold==fsc_val) for sm in samples])
            if variant=='V2_synth_only':
                calib_pool=[i for i,sm in enumerate(samples) if (not sm.is_real)]
            else:
                calib_pool=[i for i in range(len(samples)) if not test_mask_pre[i] and not val_mask_pre[i]]
            calib=calib_indices_for(samples,test_mask_pre,val_mask_pre)
            if variant=='V2_synth_only':
                # calib from synth only
                import numpy as _np
                rngc=_np.random.default_rng(42)
                calib = [int(x) for x in rngc.choice(calib_pool,size=min(12,len(calib_pool)),replace=False)]
            encoded=encode_samples(samples, base_cfg, n_frames=dataset_cfg.n_frames, target_rate=dataset_cfg.target_firing_rate, verbose=True, calib_indices=calib)
            meta=encoded['meta']
            test_mask=test_mask_pre; val_mask=val_mask_pre
            # synth handling
            synth_idx=[i for i,m in enumerate(meta) if not m['is_real']]
            if variant=='V2_synth_only':
                # train/val on synthetic, test on same real folds
                rng=np.random.default_rng(seed); perm=np.array(synth_idx); rng.shuffle(perm)
                n=len(perm); ntr=int(round(n*dataset_cfg.train_ratio))
                synth_tr=set(perm[:ntr].tolist()); synth_va=set(perm[ntr:].tolist())
                val_mask=np.array([i in synth_va for i in range(len(meta))])
                # test_mask already real test folds only; but build_split would put all other real into train.
                # So mark non-test real as neither train/val/test by putting them in val_mask? No.
                # Instead build split manually: set train_mask to synth_tr only.
                train_mask=np.array([i in synth_tr for i in range(len(meta))])
                # build split directly
                from ecosentry.arch3_dataset import apply_forest_normalization
                def take(mask):
                    return encoded['spikes'][mask], encoded['labels'][mask], encoded['forests'][mask], [m for m,mm in zip(encoded['meta'], mask.tolist()) if mm]
                tr_sp,tr_y,tr_f,tr_m = take(train_mask)
                va_sp,va_y,va_f,va_m = take(val_mask)
                te_sp,te_y,te_f,te_m = take(test_mask)
                rng2=np.random.default_rng(seed)
                tr_sp_n=apply_forest_normalization(tr_sp,tr_f,dataset_cfg,rng=np.random.default_rng(seed+10),enabled=False)
                va_sp_n=apply_forest_normalization(va_sp,va_f,dataset_cfg,rng=np.random.default_rng(seed+20),enabled=False)
                te_sp_n=apply_forest_normalization(te_sp,te_f,dataset_cfg,rng=np.random.default_rng(seed+30),enabled=False)
                aug_sp,aug_y=a3.create_augmented_dataset(tr_sp_n,tr_y,dataset_cfg) if len(tr_sp_n) else (tr_sp_n,tr_y)
                split={'train':{'spikes':aug_sp,'labels':np.asarray(aug_y)},'val':{'spikes':va_sp_n,'labels':np.asarray(va_y)},'test':{'spikes':te_sp_n,'labels':np.asarray(te_y)},
                       'forests':{'train':tr_f,'val':va_f,'test':te_f},'meta':{'train':tr_m,'val':va_m,'test':te_m},
                       'metadata':{'total_original':int(len(encoded['labels'])),'total_train':int(len(aug_y)),'total_val':int(len(va_y)),'total_test':int(len(te_y)),'class_names':CLASS_NAMES,'n_frames':int(encoded['spikes'].shape[1]),'n_neurons':int(encoded['spikes'].shape[2]),'normalization_enabled':False,'augmentation_enabled':True,'spike_gain':encoded.get('gain')}}
                # compute real overlap
                def ids(part):
                    return {m['recording_id'] for m in split['meta'][part] if m.get('is_real') and m.get('recording_id')}
                tr,va,te=ids('train'),ids('val'),ids('test')
                overlap={'train&val':len(tr&va),'train&test':len(tr&te),'val&test':len(va&te)}
                if any(v>0 for v in overlap.values()): raise RuntimeError(f'recording overlap {overlap}')
            else:
                split=build_split(encoded, test_mask, val_mask, dataset_cfg, normalize=False, augment=True, seed=seed)
                overlap=assert_no_recording_overlap(split)
            comp=split_composition(split)
            overlap=assert_no_recording_overlap(split)
            comp=split_composition(split)
            snn_cfg=make_snn_cfg(seed=seed, epochs=60)
            res=train_one(split, base_cfg, snn_cfg, run_dir, seed=seed, normalize_train_for_density=False)
            res['run']=k; res['seed']=seed; res['split_composition']=comp; res['overlap_check']=overlap
            save_json(rp,res); fold_results.append(res)
            save_json(out/'summary_partial.json', {'exp':exp_name,'completed_runs':len(fold_results),'aggregate':aggregate_fold_results(fold_results)})
        summary={'exp':exp_name,'aggregate':aggregate_fold_results(fold_results),'runs':[{'run':r['run'],'test_accuracy':r['test']['accuracy'],'test_macro_f1':r['test']['macro_f1']} for r in fold_results]}
        save_json(out/'summary.json', summary); results[variant]=summary
    return results


def run_ablation_v3_v4(real, base_cfg, dataset_cfg, out_root:Path):
    # V3: no augmentation; V4: no bandpass filter. both based on EXP4 Arm A
    results={}
    for variant in ['V3_no_aug','V4_no_bandpass']:
        exp_name=f'exp4_{variant.lower()}'
        out=out_root/exp_name; out.mkdir(parents=True, exist_ok=True)
        fold_results=[]
        for k in range(1,11):
            run_dir=out/f'run_{k}'; rp=run_dir/'result.json'
            if rp.exists(): fold_results.append(load_json(rp)); continue
            seed=41+k; print(f'=== {exp_name} run {k} seed={seed} ==='); set_global_seed(seed)
            synth = build_corpus(dataset_cfg, duration_s=10.0, sr=base_cfg.audio.sample_rate, seed=seed, n_samples=600)
            samples = list(synth) + list(real['esc']) + list(real['us']) + list(real['fsc'])
            use_bandpass = (variant!='V4_no_bandpass')
            us_test=fold_for_run(k,10); us_val=next_fold(us_test,10)
            esc_test=fold_for_run(k,5); esc_val=next_fold(esc_test,5)
            fsc_test=fold_for_run(k,5); fsc_val=next_fold(fsc_test,5)
            test_mask_pre=np.array([(sm.is_real and sm.source.startswith('UrbanSound8K:') and sm.fold==us_test) or (sm.is_real and sm.source.startswith('ESC-50:') and sm.fold==esc_test) or (sm.is_real and sm.source.startswith('FSC22:') and sm.fold==fsc_test) for sm in samples])
            val_mask_pre=np.array([(sm.is_real and sm.source.startswith('UrbanSound8K:') and sm.fold==us_val) or (sm.is_real and sm.source.startswith('ESC-50:') and sm.fold==esc_val) or (sm.is_real and sm.source.startswith('FSC22:') and sm.fold==fsc_val) for sm in samples])
            synth_idx=[i for i,sm in enumerate(samples) if not sm.is_real]
            rng=np.random.default_rng(seed); perm=np.array(synth_idx); rng.shuffle(perm)
            n=len(perm); ntr=int(round(n*dataset_cfg.train_ratio)); nva=int(round(n*dataset_cfg.val_ratio))
            synth_val=set(perm[ntr:ntr+nva].tolist()); synth_test=set(perm[ntr+nva:].tolist())
            for i in synth_idx:
                if i in synth_val: val_mask_pre[i]=True
                if i in synth_test: test_mask_pre[i]=True
            calib=calib_indices_for(samples,test_mask_pre,val_mask_pre)
            encoded=encode_samples(samples, base_cfg, n_frames=dataset_cfg.n_frames, target_rate=dataset_cfg.target_firing_rate, use_bandpass=use_bandpass, verbose=True, calib_indices=calib)
            meta=encoded['meta']
            test_mask=test_mask_pre; val_mask=val_mask_pre
            augment = (variant!='V3_no_aug')
            split=build_split(encoded, test_mask, val_mask, dataset_cfg, normalize=False, augment=augment, seed=seed)
            overlap=assert_no_recording_overlap(split); comp=split_composition(split)
            snn_cfg=make_snn_cfg(seed=seed, epochs=60)
            res=train_one(split, base_cfg, snn_cfg, run_dir, seed=seed, normalize_train_for_density=False)
            res['run']=k; res['seed']=seed; res['split_composition']=comp; res['overlap_check']=overlap
            save_json(rp,res); fold_results.append(res)
            save_json(out/'summary_partial.json', {'exp':exp_name,'completed_runs':len(fold_results),'aggregate':aggregate_fold_results(fold_results)})
        summary={'exp':exp_name,'aggregate':aggregate_fold_results(fold_results),'runs':[{'run':r['run'],'test_accuracy':r['test']['accuracy'],'test_macro_f1':r['test']['macro_f1']} for r in fold_results]}
        save_json(out/'summary.json', summary); results[variant]=summary
    return results


# ---------- reporting helpers ----------

def fmt_mean_std(ms):
    if ms is None or ms.get('mean') is None: return 'n/a'
    return f"{ms['mean']*100:.2f}% ± {ms['std']*100:.2f}% (n={ms['n']})"


def md_table(headers, rows):
    out='| ' + ' | '.join(headers) + ' |\n'
    out+='| ' + ' | '.join(['---']*len(headers)) + ' |\n'
    for r in rows:
        out+='| ' + ' | '.join(str(x) for x in r) + ' |\n'
    return out


def write_exp_md(exp_name:str, summary:Dict, out_path:Path, note:str=''):
    lines=[f'# {exp_name}', '', f'Generated: {now()}', '']
    if note: lines += [note,'']
    agg=summary.get('aggregate',{})
    if agg:
        lines += ['## Aggregate (test)', '',
                  f"- accuracy: {fmt_mean_std(agg.get("accuracy"))}",
                  f"- macro_f1: {fmt_mean_std(agg.get("macro_f1"))}", '']
        # per class
        rows=[]
        for cn in CLASS_NAMES:
            pc=agg['per_class'][cn]
            rows.append([cn, fmt_mean_std(pc['precision']), fmt_mean_std(pc['recall']), fmt_mean_std(pc['f1']), pc['support_total']])
        lines += ['### Per-class (test)', '', md_table(['class','precision','recall','f1','support'], rows), '']
        # alerts
        rows=[]
        for cn in CLASS_NAMES:
            a=agg['alerts'][cn]
            rows.append([cn,a['alerts_total'],a['false_alerts_total'],a['true_alerts_total'],a['support_total']])
        lines += ['### Alerts (test, node thresholds)', '', md_table(['class','alerts','false_alerts','true_alerts','support'], rows), '']
        # by dataset
        lines += ['### Per-dataset breakdown (test)', '']
        for ds, dv in agg.get('by_dataset',{}).items():
            lines += [f'#### {ds}', '', f"- n: {dv['n_total']}", f"- accuracy: {fmt_mean_std(dv['accuracy'])}", f"- macro_f1: {fmt_mean_std(dv['macro_f1'])}", '']
            rows=[]
            for cn in CLASS_NAMES:
                pc=dv['per_class'][cn]; al=dv['alerts'][cn]
                rows.append([cn, fmt_mean_std(pc['recall']), pc['support_total'], al['alerts_total'], al['false_alerts_total'], al['true_alerts_total']])
            lines += [md_table(['class','recall','support','alerts','false_alerts','true_alerts'], rows), '']
    # runs
    if 'runs' in summary:
        rows=[]
        for r in summary['runs']:
            rows.append([r.get('run'), r.get('seed'), f"{r.get('test_accuracy',0)*100:.2f}%", f"{r.get('test_macro_f1',0)*100:.2f}%"])
        lines += ['## Per-run', '', md_table(['run','seed','test_accuracy','test_macro_f1'], rows), '']
    out_path=Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(lines))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage', default='all')
    ap.add_argument('--esc50', default='/Users/kavyaanimi/Downloads/ECOO/datasets/ESC-50')
    ap.add_argument('--us8k', default='/Users/kavyaanimi/Downloads/ECOO/datasets/UrbanSound8K')
    ap.add_argument('--fsc22', default='/Users/kavyaanimi/Downloads/ECOO/datasets/FSC22_new')
    ap.add_argument('--out', default=str(REPO/'artifacts_corrected'))
    ap.add_argument('--results', default=str(REPO/'results'))
    ap.add_argument('--us8k-cap', type=int, default=60)
    ap.add_argument('--us8k-cap-exp5', type=int, default=400)
    ap.add_argument('--fsc22-cap-exp4', type=int, default=None) # confirm/default: use all 75 per class
    ap.add_argument('--fsc22-cap-exp5', type=int, default=None)
    ap.add_argument('--smoke', action='store_true')
    args=ap.parse_args()

    out_root=Path(args.out); out_root.mkdir(parents=True, exist_ok=True)
    results=Path(args.results); results.mkdir(parents=True, exist_ok=True)
    base_cfg=EcoSentryConfig()
    dataset_cfg=DatasetConfig()

    # save machine info
    info={'date':now(),'python':sys.version,'platform':platform.platform(),'cwd':os.getcwd(),'mem':mem_info(),
          'numpy':np.__version__}
    save_json(out_root/'env.json', info)

    stage=args.stage

    if stage in ('all','prep'):
        # 02 split check / manifest
        real4 = prepare_real_datasets(Path(args.esc50), Path(args.us8k), Path(args.fsc22), us8k_cap=args.us8k_cap, fsc22_cap=args.fsc22_cap_exp4)
        real5 = prepare_real_datasets(Path(args.esc50), Path(args.us8k), Path(args.fsc22), us8k_cap=args.us8k_cap_exp5, fsc22_cap=args.fsc22_cap_exp5)
        save_json(out_root/'manifest_exp4.json', real4['manifest'])
        save_json(out_root/'manifest_exp5.json', real5['manifest'])
        # split check
        lines=['# 02 Split Check','',f'Generated: {now()}','',
               '## FSC-22 handling','- No official fold column in FSC-22 metadata.','- Deterministic fold assignment: round-robin by recording_id within class, seed=42, n_folds=5.','- Recording IDs used as grouping key (no source recording crosses splits).','',
               '## US8K cap (EXP-4 cap=60/category)','', 'Selected evenly across 10 folds (seed=42).', '',
               '```json', json.dumps(real4['manifest']['us8k']['folds_selected_by_class'], indent=2), '```','',
               '## FSC-22 (EXP-4)', '', '```json', json.dumps(real4['manifest']['fsc22'], indent=2), '```','',
               '## ESC-50', '', '```json', json.dumps(real4['manifest']['esc50'], indent=2), '```','',
               '## EXP-5 caps', '', f"US8K cap per category: {args.us8k_cap_exp5}", '', '```json', json.dumps(real5['manifest']['us8k']['folds_selected_by_class'], indent=2), '```','',
               '```json', json.dumps(real5['manifest']['fsc22'], indent=2), '```','']
        (results/'02_split_check.md').write_text('\n'.join(lines))
        print('prep done')

    real_exp4 = prepare_real_datasets(Path(args.esc50), Path(args.us8k), Path(args.fsc22), us8k_cap=args.us8k_cap, fsc22_cap=args.fsc22_cap_exp4)
    real_exp2 = {'esc':real_exp4['esc'],'us':real_exp4['us'],'fsc':real_exp4['fsc'],'manifest':real_exp4['manifest']}
    real_exp5 = prepare_real_datasets(Path(args.esc50), Path(args.us8k), Path(args.fsc22), us8k_cap=args.us8k_cap_exp5, fsc22_cap=args.fsc22_cap_exp5)

    if stage in ('all','synthetic'):
        # synthetic-only both ways
        s_nonorm = run_synthetic_only(base_cfg, dataset_cfg, out_root, normalize=False, seed=42)
        s_norm = run_synthetic_only(base_cfg, dataset_cfg, out_root, normalize=True, seed=42)
        # zero-shot
        us_samples = real_exp4['us'] # capped? for zero-shot use full real? use all raw
        # load full for zero-shot
        esc_full,_=load_esc50_corpus(Path(args.esc50))
        us_full,_,_ = load_urbansound8k_corpus(Path(args.us8k), max_per_category=None)
        fsc_full,_,_ = load_fsc22_corpus(Path(args.fsc22), max_per_category=None)
        assign_fsc22_folds(fsc_full,5,42)
        zs1 = run_zero_shot(Path(s_nonorm['model_path']), esc_full, base_cfg, dataset_cfg, out_root/'zero_shot_esc50_nonorm.json', name='ESC50 zero-shot nonorm')
        zs3 = run_zero_shot(Path(s_nonorm['model_path']), us_full, base_cfg, dataset_cfg, out_root/'zero_shot_us8k_nonorm.json', name='US8K zero-shot nonorm')
        # also normalized-trained model zero-shot (scored without forcing norm on test clips; encoding is same)
        zs1n = run_zero_shot(Path(s_norm['model_path']), esc_full, base_cfg, dataset_cfg, out_root/'zero_shot_esc50_normtrained.json', name='ESC50 zero-shot normtrained')
        zs3n = run_zero_shot(Path(s_norm['model_path']), us_full, base_cfg, dataset_cfg, out_root/'zero_shot_us8k_normtrained.json', name='US8K zero-shot normtrained')
        lines=['# 03 Synthetic-only and Zero-shot','',f'Generated: {now()}','',
               '## Synthetic-only (seed 42)','',
               f"- nonorm (Arm A style): test acc {s_nonorm["test"]["accuracy"]*100:.2f}%, macroF1 {s_nonorm["test"]["macro_f1"]*100:.2f}%",
               f"- norm (Arm B style, forced density): test acc {s_norm["test"]["accuracy"]*100:.2f}%, macroF1 {s_norm["test"]["macro_f1"]*100:.2f}%",'',
               '## Zero-shot (synthetic-only nonorm model)', '',
               f"- EXP-1 (ESC-50, n={zs1["n"]}): acc {zs1["test"]["accuracy"]*100:.2f}%, macroF1 {zs1["test"]["macro_f1"]*100:.2f}%",
               f"- EXP-3 (US8K, n={zs3["n"]}): acc {zs3["test"]["accuracy"]*100:.2f}%, macroF1 {zs3["test"]["macro_f1"]*100:.2f}%",'',
               '### EXP-1 per-dataset/per-class', '```json', json.dumps(zs1['test']['per_class'], indent=2), '```','',
               '### EXP-3 per-dataset/per-class', '```json', json.dumps(zs3['test']['per_class'], indent=2), '```','',
               '## Zero-shot (synthetic-only norm-trained model)', '',
               f"- EXP-1 (ESC-50): acc {zs1n["test"]["accuracy"]*100:.2f}%, macroF1 {zs1n["test"]["macro_f1"]*100:.2f}%",
               f"- EXP-3 (US8K): acc {zs3n["test"]["accuracy"]*100:.2f}%, macroF1 {zs3n["test"]["macro_f1"]*100:.2f}%",'']
        (results/'03_synthetic_and_zero_shot.md').write_text('\n'.join(lines))
        print('synthetic/zero-shot done')

    if stage in ('all','exp2'):
        s=run_exp2(real_exp2, base_cfg, dataset_cfg, out_root, arm='A', n_runs=5)
        write_exp_md('EXP-2 Arm A', s, results/'04_exp2.md', note='EXP-2: synthetic(600)+ESC-50+FSC-22, 120 epochs, 5 runs. Arm A (no forced density).')
        print('exp2 done')

    if stage in ('all','exp4'):
        s=run_exp4(real_exp4, base_cfg, dataset_cfg, out_root, arm='A', n_runs=10)
        write_exp_md('EXP-4 Arm A', s, results/'05_exp4.md', note='EXP-4: synthetic(600)+ESC-50+US8K(cap60/cat)+FSC-22(all mapped), 60 epochs, 10 runs. Arm A (no forced density).')
        print('exp4 done')

    if stage in ('all','exp5'):
        s=run_exp5(real_exp5, base_cfg, dataset_cfg, out_root, arm='A', n_runs=5)
        write_exp_md('EXP-5 Arm A', s, results/'06_exp5.md', note='EXP-5: synthetic(1200)+ESC-50+US8K(cap400/cat)+FSC-22(all mapped), 120 epochs, 5 runs. Arm A. NON-STANDARD: US8K 2 test folds/run (2k-1,2k); FSC22 2-fold slice wrapped.')
        print('exp5 done')

    if stage in ('all','exp5_confirm'):
        run_exp5_ablation_confirmations(real_exp5, base_cfg, dataset_cfg, out_root, results, args.us8k_cap_exp5, args.fsc22_cap_exp5)
        print('exp5 confirmations done')

    if stage in ('all','armb'):
        # Arm B for EXP4 and EXP5 (and EXP2 if needed) - run as separate
        s4=run_exp4(real_exp4, base_cfg, dataset_cfg, out_root, arm='B', n_runs=10)
        s5=run_exp5(real_exp5, base_cfg, dataset_cfg, out_root, arm='B', n_runs=5)
        s2=run_exp2(real_exp2, base_cfg, dataset_cfg, out_root, arm='B', n_runs=5)
        # write combined
        lines=['# 07 Arm B (forced 25% density during train/val/test; also scored without on test)', '', f'Generated: {now()}','']
        for name,s in [('EXP2 Arm B',s2),('EXP4 Arm B',s4),('EXP5 Arm B',s5)]:
            lines += [f'## {name}', '', f"- accuracy: {fmt_mean_std(s['aggregate']['accuracy'])}", f"- macro_f1: {fmt_mean_std(s['aggregate']['macro_f1'])}", '']
        (results/'07_arm_b.md').write_text('\n'.join(lines))
        print('armb done')

    if stage in ('all','ablations'):
        # V1/V2/V3/V4/V5
        v12=run_ablation_v1_v2(real_exp4, base_cfg, dataset_cfg, out_root)
        v34=run_ablation_v3_v4(real_exp4, base_cfg, dataset_cfg, out_root)
        # V5 is EXP4 arm B
        lines=['# 08 Ablations (baseline: EXP-4 Arm A)', '', f'Generated: {now()}','']
        base=load_json(out_root/'exp4_arm_a'/'summary.json')
        def row(name, summ):
            agg=summ['aggregate']; g=agg['per_class']['gunshot']['recall']
            return [name, fmt_mean_std(agg['accuracy']), fmt_mean_std(agg['macro_f1']), fmt_mean_std(g), agg['alerts']['gunshot']['alerts_total'], agg['alerts']['gunshot']['false_alerts_total']]
        rows=[]
        if base: rows.append(row('Baseline EXP4 Arm A', base))
        for k,summ in v12.items(): rows.append(row(k,summ))
        for k,summ in v34.items(): rows.append(row(k,summ))
        b=load_json(out_root/'exp4_arm_b'/'summary.json')
        if b: rows.append(row('V5 forced density (EXP4 Arm B)', b))
        lines += [md_table(['variant','accuracy','macro_f1','gunshot_recall','gunshot_alerts','gunshot_false_alerts'], rows), '']
        # significance-style check vs baseline std
        if base:
            bacc=base['aggregate']['accuracy']; bf1=base['aggregate']['macro_f1']; bgun=base['aggregate']['per_class']['gunshot']['recall']
            lines += ['','## Deviation vs baseline (EXP4 Arm A)','','| variant | d_acc | d_macro_f1 | d_gunshot_recall | exceeds baseline std? |','|---|---:|---:|---:|---|']
            for name,summ in [('Baseline',base)]+list(v12.items())+list(v34.items())+([('V5 forced density',b)] if b else []):
                if name=='Baseline': continue
                agg=summ['aggregate']
                da=agg['accuracy']['mean']-bacc['mean']; df=agg['macro_f1']['mean']-bf1['mean']; dg=agg['per_class']['gunshot']['recall']['mean']-bgun['mean']
                ex = (abs(da)> (bacc['std'] or 0)) or (abs(df)> (bf1['std'] or 0)) or (abs(dg)> (bgun['std'] or 0))
                lines.append(f"| {name} | {da*100:+.2f}pp | {df*100:+.2f}pp | {dg*100:+.2f}pp | {'YES' if ex else 'no'} |")
            lines += ['','Variants exceeding baseline std should be confirmed on EXP-5 (not auto-run here; see PROGRESS).']
        (results/'08_ablation.md').write_text('\n'.join(lines))
        print('ablations done')

    if stage in ('all','final'):
        lines=['# 09 Final Summary','',f'Generated: {now()}','',
               '## Scope','- Corrected rerun (fold-safe, leakage-safe, Arm A no forced density).','- Datasets: ESC-50, UrbanSound8K, FSC-22 (deterministic recording-grouped 5-fold assignment; no official FSC folds).','- One job at a time; per-run checkpoints/resume; per-clip predictions saved.','',
               '## Earlier figures (comparison only; NOT same method / NOT targets)',
               '- Earlier (real-clips-only scoring but forced density, random splits, shared recordings): EXP-2 acc 57.7%; EXP-4 acc 59.3%, gunshot recall 6.8%; EXP-5 acc 78.6%, gunshot recall 70.5%.',
               '- Same EXP-5 models without forced density: 60.1% acc, 4/414 real gunshots correct, 81 false gunshot alerts.',
               '- Paper reported: 65.8%, 65.8%, 80.2%.','']
        def add_sum(title, path):
            s=load_json(path)
            if not s: 
                lines.append(f'## {title}\n- MISSING ({path})\n'); return None
            a=s['aggregate']
            lines.extend([f'## {title}', f"- accuracy: {fmt_mean_std(a['accuracy'])}", f"- macro_f1: {fmt_mean_std(a['macro_f1'])}",
                      f"- gunshot recall: {fmt_mean_std(a['per_class']['gunshot']['recall'])} (support {a['per_class']['gunshot']['support_total']})",
                      f"- gunshot alerts/false: {a['alerts']['gunshot']['alerts_total']}/{a['alerts']['gunshot']['false_alerts_total']}", ''])
            return s
        add_sum('EXP-2 Arm A', out_root/'exp2_arm_a'/'summary.json')
        add_sum('EXP-4 Arm A', out_root/'exp4_arm_a'/'summary.json')
        add_sum('EXP-5 Arm A (NON-STANDARD 2-fold test slices)', out_root/'exp5_arm_a'/'summary.json')
        add_sum('EXP-4 Arm B (forced density)', out_root/'exp4_arm_b'/'summary.json')
        add_sum('EXP-5 Arm B (forced density)', out_root/'exp5_arm_b'/'summary.json')
        lines += ['## Ablations','See `results/08_ablation.md`.','', '## Zero-shot / synthetic-only','See `results/03_synthetic_and_zero_shot.md`.','',
                  '## Known limitations / unknowns',
                  '- FSC-22 has no official folds; deterministic recording-grouped assignment used (documented).',
                  '- EXP-5 uses non-standard 2-fold test slices for US8K and FSC-22 (documented).',
                  '- 16GB RAM machine borderline for EXP-5; any OOM/restarts recorded in PROGRESS/logs.',
                  '- Environment versions differ from requested pins (see 00_setup.md).',
                  '- Results should be interpreted with small/imbalanced real gunshot/chainsaw support and synthetic-vs-real domain shift.']
        (results/'09_final_summary.md').write_text('\n'.join(lines))
        print('final summary written')

    print('stage done:', stage)

if __name__ == '__main__':
    main()
