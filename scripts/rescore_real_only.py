#!/usr/bin/env python3
"""Rescore saved predictions/models for real-only headline metrics.
No retraining. Writes to results/rescored/.
"""
from __future__ import annotations
import argparse, csv, json, math, os, re, sys, zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO)); sys.path.insert(0,str(REPO/'scripts'))
from ecosentry import arch3_dataset as a3
from ecosentry.arch4_training import SpikingNetwork, softmax
from ecosentry.arch1_audio import extract_mel_spectrogram
from ecosentry.arch2_spikes import convert_mel_to_spikes
from ecosentry.config import AudioConfig, CLASS_NAMES, DatasetConfig, EcoSentryConfig, SNNConfig
from ecosentry.synth import SynthSample, build_corpus
from esc50_loader import load_esc50_corpus
from fsc22_loader import load_fsc22_corpus
from urbansound8k_loader import load_urbansound8k_corpus
# reuse helpers from runner
import run_corrected_experiments as R

CLASSES=CLASS_NAMES
THREAT=['gunshot','chainsaw']
CUR_THR={'gunshot':0.90,'chainsaw':0.80,'vehicle':0.95,'ambient':0.85}
DEFAULT_THR=0.85

def load_json(p): return json.load(open(p))
def save_json(p,obj): p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(obj,indent=2,ensure_ascii=False))
def now(): return R.now()


# ---- freesound ID maps ----

def load_freesound_maps():
    esc_rows=list(csv.DictReader(open('/Users/kavyaanimi/Downloads/ECOO/datasets/ESC-50/meta/esc50.csv')))
    esc_file_to_fsid={r['filename']:str(r['src_file']) for r in esc_rows}
    us_rows=list(csv.DictReader(open('/Users/kavyaanimi/Downloads/ECOO/datasets/UrbanSound8K/UrbanSound8K.csv')))
    us_file_to_fsid={r['slice_file_name']:r['slice_file_name'].split('-')[0] for r in us_rows}
    fsc_rows=list(csv.DictReader(open('/Users/kavyaanimi/Downloads/ECOO/datasets/FSC22_new/Metadata/Metadata V1.0 FSC22.csv')))
    def fsc_freesound_id(name):
        base=name
        if base.lower().endswith('.wav'): base=base[:-4]
        m=re.match(r'^(\d+)', base)
        return m.group(1) if m else None
    fsc_file_to_fsid={r['Source File Name']:fsc_freesound_id(r['Source File Name']) for r in fsc_rows}
    # also source file full for FSC22 matching attempts
    fsc_source_names={r['Source File Name'] for r in fsc_rows}
    return esc_file_to_fsid, us_file_to_fsid, fsc_file_to_fsid, fsc_source_names

ESC_FSID, US_FSID, FSC_FSID, FSC_SOURCE_NAMES = load_freesound_maps()

def freesound_id_for_clip(clip):
    if not clip.get('is_real'): return None
    src=clip.get('source','')
    rid=clip.get('recording_id') or ''
    fn = rid.split(':',1)[1] if ':' in rid else src.split(':')[-1]
    if src.startswith('ESC-50:') or rid.startswith('ESC-50:'):
        fid=ESC_FSID.get(fn)
        return {'kind':'freesound','id':fid,'dataset':'ESC-50','file':fn} if fid else {'kind':'esc_unknown','id':fn,'dataset':'ESC-50','file':fn}
    if src.startswith('UrbanSound8K:') or rid.startswith('US8K:'):
        fid=US_FSID.get(fn)
        if fid is None:
            part=fn.split('-')[0]
            fid=part if part.isdigit() else None
        return {'kind':'freesound','id':fid,'dataset':'UrbanSound8K','file':fn} if fid else {'kind':'us8k_unknown','id':fn,'dataset':'UrbanSound8K','file':fn}
    if src.startswith('FSC22:') or rid.startswith('FSC22:'):
        fid=FSC_FSID.get(fn)
        return {'kind':'freesound_via_fsc_source','id':fid,'dataset':'FSC22','file':fn} if fid else {'kind':'fsc_unknown','id':None,'dataset':'FSC22','file':fn}
    return {'kind':'unknown','id':None,'dataset':src.split(':')[0],'file':fn}

# ---- metrics ----

def metrics_for_clips(clips, thr=None):
    if thr is None: thr=CUR_THR
    y_true=np.array([c['true_label'] for c in clips],dtype=int)
    y_pred=np.array([c['pred_label'] for c in clips],dtype=int)
    conf=np.array([c['confidence'] for c in clips],dtype=float)
    n=len(clips)
    if n==0: return None
    cm=np.zeros((4,4),dtype=int)
    for t,p in zip(y_true,y_pred): cm[t,p]+=1
    per={}
    for i,name in enumerate(CLASSES):
        tp=int(((y_pred==i)&(y_true==i)).sum()); fp=int(((y_pred==i)&(y_true!=i)).sum()); fn=int(((y_pred!=i)&(y_true==i)).sum())
        sup=int((y_true==i).sum()); prec=tp/(tp+fp) if (tp+fp) else 0.0; rec=tp/sup if sup else 0.0
        f1=2*prec*rec/(prec+rec) if (prec+rec) else 0.0
        per[name]={'support':sup,'tp':tp,'fp':fp,'fn':fn,'precision':prec,'recall':rec,'f1':f1}
    acc=float((y_pred==y_true).mean()); macro_f1=float(np.mean([per[nm]['f1'] for nm in CLASSES]))
    alerts={}
    for name in THREAT:
        i=CLASSES.index(name); t=thr.get(name, DEFAULT_THR)
        fired=(y_pred==i)&(conf>t)
        true_alerts=int((fired&(y_true==i)).sum()); false_alerts=int((fired&(y_true!=i)).sum()); total=int(fired.sum())
        prec=true_alerts/total if total else 0.0; support=int((y_true==i).sum())
        alerts[name]={'threshold':float(t),'alerts':total,'true_alerts':true_alerts,'false_alerts':false_alerts,'precision':prec,'support':support,'alert_recall':true_alerts/support if support else None}
    return {'n':n,'accuracy':acc,'macro_f1':macro_f1,'per_class':per,'confusion_matrix':cm.tolist(),'alerts':alerts}

def mean_std(vals):
    vals=[v for v in vals if v is not None]
    if not vals: return {'mean':None,'std':None,'n':0}
    return {'mean':float(np.mean(vals)),'std':float(np.std(vals)),'n':len(vals)}

def aggregate_runs(run_metrics):
    out={'n_runs':len(run_metrics)}
    out['accuracy']=mean_std([m['accuracy'] for m in run_metrics])
    out['macro_f1']=mean_std([m['macro_f1'] for m in run_metrics])
    out['per_class']={}
    for name in CLASSES:
        out['per_class'][name]={k:mean_std([m['per_class'][name][k] for m in run_metrics]) for k in ['precision','recall','f1']}
        out['per_class'][name]['support_total']=int(sum(m['per_class'][name]['support'] for m in run_metrics))
    out['alerts']={}
    for name in THREAT:
        out['alerts'][name]={k:mean_std([m['alerts'][name][k] for m in run_metrics]) for k in ['alert_recall','precision']}
        for k in ['alerts','true_alerts','false_alerts','support']:
            out['alerts'][name][f'{k}_total']=int(sum(m['alerts'][name][k] for m in run_metrics))
    pooled=np.sum([np.array(m['confusion_matrix']) for m in run_metrics],axis=0)
    out['pooled_confusion_matrix']=pooled.astype(int).tolist(); out['pooled_n']=int(sum(m['n'] for m in run_metrics))
    return out

def fmt_pct(x, digits=2):
    if x is None: return 'n/a'
    return f'{x*100:.{digits}f}%'
def fmt_ms(m, digits=2):
    if m is None or m.get('mean') is None: return 'n/a'
    return f"{m['mean']*100:.{digits}f}% ± {m['std']*100:.{digits}f}% (n={m['n']})"

def get_run_dirs(exp_name):
    base=REPO/'artifacts_corrected'/exp_name
    if not base.exists(): return []
    runs=sorted([p for p in base.glob('run_*') if p.is_dir()], key=lambda p:int(p.name.split('_')[1]))
    return runs

def load_preds(path):
    return json.load(open(path))['clips']

def load_run(run_dir, pred_name='test_predictions.json'):
    r=load_json(run_dir/'result.json')
    clips=load_preds(run_dir/pred_name)
    return r, clips

def clip_key(c):
    # stable key for same clip across variants? use recording_id+source+true_label+fold
    return (c.get('source'), c.get('recording_id'), c.get('fold'), c.get('true_label'), c.get('is_real'))

def select_threshold(val_clips, class_name, max_fa_rate=0.05):
    # rule fixed in advance: highest recall with at most 5% false alerts on non-threat clips.
    # tie-break: lower false-alert rate, then higher precision, then lower threshold.
    i=CLASSES.index(class_name)
    y_true=np.array([c['true_label'] for c in val_clips],dtype=int)
    y_pred=np.array([c['pred_label'] for c in val_clips],dtype=int)
    conf=np.array([c['confidence'] for c in val_clips],dtype=float)
    support=int((y_true==i).sum()); non_threat=int((y_true!=i).sum())
    cands=sorted(set([0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.85,0.9,0.95,0.99,0.999]+[float(x) for x in conf[(y_pred==i)]]))
    best=None; any_ok=False
    for t in cands:
        fired=(y_pred==i)&(conf>t)
        tp=int((fired&(y_true==i)).sum()); fp=int((fired&(y_true!=i)).sum())
        fa_rate=fp/non_threat if non_threat else 0.0
        rec=tp/support if support else 0.0; prec=tp/(tp+fp) if (tp+fp) else 0.0
        ok = fa_rate <= max_fa_rate
        if ok:
            any_ok=True
            score=(rec, -fa_rate, prec, -t)
            if best is None or score>best[0]: best=(score,t,rec,fa_rate,prec,tp,fp,support,non_threat,True)
    if not any_ok:
        # report explicitly; choose min FA rate then highest recall then higher precision then lower t
        for t in cands:
            fired=(y_pred==i)&(conf>t)
            tp=int((fired&(y_true==i)).sum()); fp=int((fired&(y_true!=i)).sum())
            fa_rate=fp/non_threat if non_threat else 0.0
            rec=tp/support if support else 0.0; prec=tp/(tp+fp) if (tp+fp) else 0.0
            score=(-fa_rate, rec, prec, -t)
            if best is None or score>best[0]: best=(score,t,rec,fa_rate,prec,tp,fp,support,non_threat,False)
    return {'threshold':float(best[1]),'recall':best[2],'fa_rate':best[3],'precision':best[4],'tp':best[5],'fp':best[6],'support':best[7],'non_threat':best[8],'constraint_satisfied':best[9],'rule':'highest recall with <=5% false alerts on non-threat real validation clips; tie-break lower FA rate, higher precision, lower threshold'}


def per_dataset_breakdown(clips, thr=None):
    groups=defaultdict(list)
    for c in clips:
        if c.get('is_real'):
            ds=c['source'].split(':')[0]
        else:
            ds='synthetic'
        groups[ds].append(c)
    return {k:metrics_for_clips(v,thr) for k,v in sorted(groups.items())}


def collect_real_synth(clips):
    real=[c for c in clips if c.get('is_real')]
    syn=[c for c in clips if not c.get('is_real')]
    return real, syn

def run_report(exp_name, arm, pred_name='test_predictions.json', label_suffix=''):
    runs=[]
    for rd in get_run_dirs(exp_name):
        r,clips=load_run(rd,pred_name)
        real,syn=collect_real_synth(clips)
        mr=metrics_for_clips(real)
        ms=metrics_for_clips(syn)
        runs.append({'run':r.get('run'),'seed':r.get('seed'),'run_dir':str(rd),'result':r,'n_test_total':len(clips),'n_real':len(real),'n_synth':len(syn),'real':mr,'synth':ms,'real_clips':real,'synth_clips':syn,'all_clips':clips})
    return runs

def summarize_runs(runs, key='real'):
    ms=[rr[key] for rr in runs if rr.get(key)]
    agg=aggregate_runs(ms) if ms else None
    per_run=[]
    for rr in runs:
        m=rr.get(key)
        row={'run':rr['run'],'seed':rr['seed'],'n':m['n'] if m else 0,'accuracy':m['accuracy'] if m else None,'macro_f1':m['macro_f1'] if m else None}
        for name in CLASSES:
            row[f'recall_{name}']=m['per_class'][name]['recall'] if m else None
            row[f'support_{name}']=m['per_class'][name]['support'] if m else None
        for name in THREAT:
            row[f'alerts_{name}']=m['alerts'][name]['alerts'] if m else None
            row[f'false_alerts_{name}']=m['alerts'][name]['false_alerts'] if m else None
            row[f'true_alerts_{name}']=m['alerts'][name]['true_alerts'] if m else None
            row[f'alert_precision_{name}']=m['alerts'][name]['precision'] if m else None
        # folds tested
        real=rr.get('real_clips',[])
        folds={}
        for c in real:
            ds=c['source'].split(':')[0]
            folds.setdefault(ds,set()).add(c.get('fold'))
        row['test_folds']={k:sorted(v) for k,v in folds.items()}
        per_run.append(row)
    return agg, per_run


def markdown_table(headers, rows):
    out=['| ' + ' | '.join(headers) + ' |','| ' + ' | '.join(['---']*len(headers)) + ' |']
    for r in rows: out.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    return '\n'.join(out)


def cm_md(cm):
    headers=['true\\pred']+CLASSES
    rows=[]
    for i,name in enumerate(CLASSES):
        rows.append([name]+list(cm[i]))
    return markdown_table(headers, rows)


def write_exp_rescore(title, runs, arm, out_path, extra_note=''):
    real_agg, real_per = summarize_runs(runs,'real')
    syn_agg, syn_per = summarize_runs(runs,'synth')
    lines=[f'# {title}', '', f'Generated: {now()}', '', 'Headline = **real clips only**. Synthetic shown separately.', extra_note, '']
    # per-run
    lines += ['## Real-only (headline)', '']
    if real_agg:
        lines += [f"- accuracy: {fmt_ms(real_agg['accuracy'])}", f"- macro_f1: {fmt_ms(real_agg['macro_f1'])}", f"- pooled_n: {real_agg['pooled_n']}", '']
        lines += ['### Per-class (real-only, mean ± std over runs)', '', markdown_table(['class','precision','recall','f1','support_total'], [
            [name, fmt_ms(real_agg['per_class'][name]['precision']), fmt_ms(real_agg['per_class'][name]['recall']), fmt_ms(real_agg['per_class'][name]['f1']), real_agg['per_class'][name]['support_total']] for name in CLASSES
        ]), '']
        lines += ['### Alerts (real-only, gunshot/chainsaw only; node never alerts for vehicle/ambient)', '', markdown_table(['class','alert_recall(mean±std)','precision(mean±std)','true_alerts_total','false_alerts_total','alerts_total','support_total'], [
            [name, fmt_ms(real_agg['alerts'][name]['alert_recall']), fmt_ms(real_agg['alerts'][name]['precision']), real_agg['alerts'][name]['true_alerts_total'], real_agg['alerts'][name]['false_alerts_total'], real_agg['alerts'][name]['alerts_total'], real_agg['alerts'][name]['support_total']] for name in THREAT
        ]), '']
        lines += ['### Pooled confusion matrix (real-only, sum over runs)', '', cm_md(real_agg['pooled_confusion_matrix']), '']
        # per-run table
        rows=[]
        for r in real_per:
            rows.append([r['run'], r['seed'], r['n'], fmt_pct(r['accuracy']), fmt_pct(r['macro_f1']), fmt_pct(r['recall_gunshot']), fmt_pct(r['recall_chainsaw']), r['true_alerts_gunshot'], r['false_alerts_gunshot'], r['true_alerts_chainsaw'], r['false_alerts_chainsaw'], json.dumps(r['test_folds'])])
        lines += ['### Per-run (real-only)', '', markdown_table(['run','seed','n_real','accuracy','macro_f1','gunshot_recall','chainsaw_recall','gun_true_alerts','gun_false_alerts','saw_true_alerts','saw_false_alerts','test_folds'], rows), '']
    # synthetic
    lines += ['## Synthetic (separate, not headline)', '']
    if syn_agg:
        lines += [f"- accuracy: {fmt_ms(syn_agg['accuracy'])}", f"- macro_f1: {fmt_ms(syn_agg['macro_f1'])}", f"- pooled_n: {syn_agg['pooled_n']}", '']
        lines += [markdown_table(['class','precision','recall','f1','support_total'], [[name, fmt_ms(syn_agg['per_class'][name]['precision']), fmt_ms(syn_agg['per_class'][name]['recall']), fmt_ms(syn_agg['per_class'][name]['f1']), syn_agg['per_class'][name]['support_total']] for name in CLASSES]), '']
    out_path=Path(out_path); out_path.parent.mkdir(parents=True,exist_ok=True)
    out_path.write_text('\n'.join(lines))
    return {'real_agg':real_agg,'syn_agg':syn_agg,'real_per':real_per,'syn_per':syn_per}


def build_real_index():
    # returns dict by dataset for freesound ids
    esc_rows=list(csv.DictReader(open('/Users/kavyaanimi/Downloads/ECOO/datasets/ESC-50/meta/esc50.csv')))
    esc_by_file={r['filename']:r for r in esc_rows}
    us_rows=list(csv.DictReader(open('/Users/kavyaanimi/Downloads/ECOO/datasets/UrbanSound8K/UrbanSound8K.csv')))
    us_by_file={r['slice_file_name']:r for r in us_rows}
    fsc_rows=list(csv.DictReader(open('/Users/kavyaanimi/Downloads/ECOO/datasets/FSC22_new/Metadata/Metadata V1.0 FSC22.csv')))
    fsc_by_file={r['Source File Name']:r for r in fsc_rows}
    return esc_by_file, us_by_file, fsc_by_file

ESC_BY_FILE, US_BY_FILE, FSC_BY_FILE = build_real_index()

def overlap_info():
    esc_ids={str(r['src_file']) for r in ESC_BY_FILE.values()}
    us_ids={r['slice_file_name'].split('-')[0] for r in US_BY_FILE.values()}
    overlap=esc_ids & us_ids
    # FSC22: source names like 17548__A.wav - leading digits look like freesound ids; but need to be cautious
    fsc_ids=set()
    fsc_map=defaultdict(list)
    for fn in FSC_BY_FILE:
        fid=fsc_freesound_id(fn)
        if fid:
            fsc_ids.add(fid); fsc_map[fid].append(fn)
    # also check if any fsc source id matches esc/us
    esc_fsc=esc_ids & fsc_ids
    us_fsc=us_ids & fsc_ids
    return {
        'esc_freesound_ids':len(esc_ids),
        'us_freesound_ids':len(us_ids),
        'fsc_source_numeric_ids':len(fsc_ids),
        'esc_us_overlap_ids':sorted(overlap),
        'esc_us_overlap_count':len(overlap),
        'esc_fsc_overlap_ids':sorted(esc_fsc),
        'esc_fsc_overlap_count':len(esc_fsc),
        'us_fsc_overlap_ids':sorted(us_fsc),
        'us_fsc_overlap_count':len(us_fsc),
        'fsc_match_note':'FSC22 Source File Name begins with a numeric prefix; treated as candidate Freesound ID when numeric. Manual confirmation not available from local metadata alone.'
    }

def fsc_freesound_id(name):
    base=name
    if base.lower().endswith('.wav'): base=base[:-4]
    m=re.match(r'^(\d+)', base)
    return m.group(1) if m else None


def pick_arm_b_predictions(run_dir):
    # with forced density = test_predictions.json (trained/evaluated under B)
    # without forced density = test_predictions_no_norm.json (if exists) else need compute from saved model
    with_p = run_dir/'test_predictions.json'
    no_p = run_dir/'test_predictions_no_norm.json'
    return with_p, (no_p if no_p.exists() else None)


def compute_missing_nonorm_predictions(run_dir, base_cfg, dataset_cfg, esc50, us8k, fsc22):
    # compute from saved model on the same test clips but without forced density.
    # Need to reconstruct the exact split for this run.
    r=load_json(run_dir/'result.json')
    seed=r['seed']; run=r['run']
    model_path=run_dir/'model.npz'
    if not model_path.exists(): model_path=Path(r['model_path'])
    model=SpikingNetwork.load(model_path)
    # determine exp type from path
    exp=run_dir.parent.name
    # reconstruct real datasets/samples based on exp
    if exp.startswith('exp2_'):
        # exp2 uses ESC-50 + FSC-22 only (no US8K). Load directly.
        esc,_ = R.load_esc50_corpus(Path(esc50))
        fsc,_,_ = R.load_fsc22_corpus(Path(fsc22), max_per_category=None)
        R.assign_fsc22_folds(fsc,5,42)
        synth=R.build_corpus(dataset_cfg, duration_s=10.0, sr=base_cfg.audio.sample_rate, seed=seed, n_samples=600)
        samples=list(synth)+list(esc)+list(fsc)
        k=run
        esc_test=[R.fold_for_run(k,5)]; esc_val=[R.next_fold(esc_test[0],5)]
        fsc_test=[R.fold_for_run(k,5)]; fsc_val=[R.next_fold(fsc_test[0],5)]
        test_mask=np.array([(s.is_real and s.source.startswith('ESC-50:') and s.fold in esc_test) or (s.is_real and s.source.startswith('FSC22:') and s.fold in fsc_test) for s in samples])
        val_mask=np.array([(s.is_real and s.source.startswith('ESC-50:') and s.fold in esc_val) or (s.is_real and s.source.startswith('FSC22:') and s.fold in fsc_val) for s in samples])
    elif exp.startswith('exp4_'):
        real=R.prepare_real_datasets(Path(esc50), Path(us8k), Path(fsc22), us8k_cap=60, fsc22_cap=None)
        synth=R.build_corpus(dataset_cfg, duration_s=10.0, sr=base_cfg.audio.sample_rate, seed=seed, n_samples=600)
        samples=list(synth)+list(real['esc'])+list(real['us'])+list(real['fsc'])
        k=run
        us_test=R.fold_for_run(k,10); us_val=R.next_fold(us_test,10)
        esc_test=R.fold_for_run(k,5); esc_val=R.next_fold(esc_test,5)
        fsc_test=R.fold_for_run(k,5); fsc_val=R.next_fold(fsc_test,5)
        test_mask=np.array([(s.is_real and s.source.startswith('UrbanSound8K:') and s.fold==us_test) or (s.is_real and s.source.startswith('ESC-50:') and s.fold==esc_test) or (s.is_real and s.source.startswith('FSC22:') and s.fold==fsc_test) for s in samples])
        val_mask=np.array([(s.is_real and s.source.startswith('UrbanSound8K:') and s.fold==us_val) or (s.is_real and s.source.startswith('ESC-50:') and s.fold==esc_val) or (s.is_real and s.source.startswith('FSC22:') and s.fold==fsc_val) for s in samples])
    elif exp.startswith('exp5_'):
        real=R.prepare_real_datasets(Path(esc50), Path(us8k), Path(fsc22), us8k_cap=400, fsc22_cap=None)
        synth=R.build_corpus(dataset_cfg, duration_s=10.0, sr=base_cfg.audio.sample_rate, seed=seed, n_samples=1200)
        samples=list(synth)+list(real['esc'])+list(real['us'])+list(real['fsc'])
        k=run
        us_test=R.two_fold_slice(k,10); us_val=[R.next_fold(us_test[-1],10)]
        esc_test=[R.fold_for_run(k,5)]; esc_val=[R.next_fold(esc_test[0],5)]
        fsc_test=R.two_fold_slice(k,5); fsc_val=[R.next_fold(fsc_test[-1],5)]
        test_mask=np.array([(s.is_real and s.source.startswith('UrbanSound8K:') and s.fold in us_test) or (s.is_real and s.source.startswith('ESC-50:') and s.fold in esc_test) or (s.is_real and s.source.startswith('FSC22:') and s.fold in fsc_test) for s in samples])
        val_mask=np.array([(s.is_real and s.source.startswith('UrbanSound8K:') and s.fold in us_val) or (s.is_real and s.source.startswith('ESC-50:') and s.fold in esc_val) or (s.is_real and s.source.startswith('FSC22:') and s.fold in fsc_val) for s in samples])
        # add synth val/test split
        synth_idx=[i for i,sm in enumerate(samples) if not sm.is_real]
        rng=np.random.default_rng(seed); perm=np.array(synth_idx); rng.shuffle(perm)
        n=len(perm); ntr=int(round(n*dataset_cfg.train_ratio)); nva=int(round(n*dataset_cfg.val_ratio))
        synth_val=set(perm[ntr:ntr+nva].tolist()); synth_test=set(perm[ntr+nva:].tolist())
        for i in synth_idx:
            if i in synth_val: val_mask[i]=True
            if i in synth_test: test_mask[i]=True
    else:
        raise ValueError(exp)
    # for exp2/exp4 synth was included in split via build_split logic; but build_split uses masks over encoded arrays.
    # We need to follow same logic as original to get the same test clip ordering/membership.
    # Easiest: encode and build split with normalize=False for nonorm test.
    calib=R.calib_indices_for(samples, test_mask, val_mask)
    encoded=R.encode_samples(samples, base_cfg, n_frames=dataset_cfg.n_frames, target_rate=dataset_cfg.target_firing_rate, use_bandpass=True, verbose=False, calib_indices=calib)
    # build split without normalization
    split_nonorm=R.build_split(encoded, test_mask, val_mask, dataset_cfg, normalize=False, augment=True, seed=seed)
    metrics=R.compute_full_metrics(model, split_nonorm['test'], split_nonorm['meta']['test'], base_cfg)
    out={'clips':metrics['clips']}
    save_json(run_dir/'test_predictions_no_norm.json', out)
    # also store summary
    m=dict(metrics); m.pop('clips',None)
    save_json(run_dir/'test_no_norm_result.json', {'status':'ok','model_path':str(model_path),'test':m,'note':'rescored from saved model with normalize=False on test clips'})
    return out['clips']

def ensure_no_norm_predictions(run_dir, base_cfg, dataset_cfg, esc50, us8k, fsc22):
    p=run_dir/'test_predictions_no_norm.json'
    if p.exists():
        return load_preds(p)
    print(f'  computing missing no-norm predictions for {run_dir} (inference only, no training)')
    return compute_missing_nonorm_predictions(run_dir, base_cfg, dataset_cfg, esc50, us8k, fsc22)


def write_arm_b_report(exp_name, title, out_path, base_cfg, dataset_cfg, esc50,us8k,fsc22):
    runs_with=[]; runs_without=[]
    for rd in get_run_dirs(exp_name):
        r,clips=load_run(rd,'test_predictions.json')
        real,syn=collect_real_synth(clips)
        runs_with.append({'run':r.get('run'),'seed':r.get('seed'),'run_dir':str(rd),'result':r,'n_test_total':len(clips),'n_real':len(real),'n_synth':len(syn),'real':metrics_for_clips(real),'synth':metrics_for_clips(syn),'real_clips':real,'synth_clips':syn,'all_clips':clips})
        # without forced density
        no_clips=ensure_no_norm_predictions(rd, base_cfg, dataset_cfg, esc50,us8k,fsc22)
        real2,syn2=collect_real_synth(no_clips)
        runs_without.append({'run':r.get('run'),'seed':r.get('seed'),'run_dir':str(rd),'result':r,'n_test_total':len(no_clips),'n_real':len(real2),'n_synth':len(syn2),'real':metrics_for_clips(real2),'synth':metrics_for_clips(syn2),'real_clips':real2,'synth_clips':syn2,'all_clips':no_clips})
    agg_w, per_w = summarize_runs(runs_with,'real')
    agg_wo, per_wo = summarize_runs(runs_without,'real')
    syn_w,_=summarize_runs(runs_with,'synth')
    syn_wo,_=summarize_runs(runs_without,'synth')
    lines=[f'# {title}', '', f'Generated: {now()}', '', 'Headline = **real clips only**. Arm B trained with forced 25% density; reported both with and without forced density on test clips.', '']
    def block(label, agg, per, syn_agg):
        out=[f'## {label} (real-only headline)','']
        if agg:
            out += [f"- accuracy: {fmt_ms(agg['accuracy'])}", f"- macro_f1: {fmt_ms(agg['macro_f1'])}", f"- pooled_n: {agg['pooled_n']}", '']
            out += ['### Per-class', '', markdown_table(['class','precision','recall','f1','support_total'], [[name, fmt_ms(agg['per_class'][name]['precision']), fmt_ms(agg['per_class'][name]['recall']), fmt_ms(agg['per_class'][name]['f1']), agg['per_class'][name]['support_total']] for name in CLASSES]), '']
            out += ['### Alerts (gunshot/chainsaw only; node never alerts for vehicle/ambient)', '', markdown_table(['class','alert_recall(mean±std)','precision(mean±std)','true_alerts_total','false_alerts_total','alerts_total','support_total'], [[name, fmt_ms(agg['alerts'][name]['alert_recall']), fmt_ms(agg['alerts'][name]['precision']), agg['alerts'][name]['true_alerts_total'], agg['alerts'][name]['false_alerts_total'], agg['alerts'][name]['alerts_total'], agg['alerts'][name]['support_total']] for name in THREAT]), '']
            out += ['### Pooled confusion matrix', '', cm_md(agg['pooled_confusion_matrix']), '']
            rows=[]
            for r in per:
                rows.append([r['run'],r['seed'],r['n'],fmt_pct(r['accuracy']),fmt_pct(r['macro_f1']),fmt_pct(r['recall_gunshot']),fmt_pct(r['recall_chainsaw']),r['true_alerts_gunshot'],r['false_alerts_gunshot'],r['true_alerts_chainsaw'],r['false_alerts_chainsaw'],json.dumps(r['test_folds'])])
            out += ['### Per-run', '', markdown_table(['run','seed','n_real','accuracy','macro_f1','gunshot_recall','chainsaw_recall','gun_true_alerts','gun_false_alerts','saw_true_alerts','saw_false_alerts','test_folds'], rows), '']
        out += [f'### Synthetic (separate, not headline)', '']
        if syn_agg:
            out += [f"- accuracy: {fmt_ms(syn_agg['accuracy'])}", f"- macro_f1: {fmt_ms(syn_agg['macro_f1'])}", f"- pooled_n: {syn_agg['pooled_n']}", '']
        return out
    lines += block('Arm B — WITH forced density on test clips', agg_w, per_w, syn_w)
    lines += block('Arm B — WITHOUT forced density on test clips (same saved model)', agg_wo, per_wo, syn_wo)
    out_path=Path(out_path); out_path.parent.mkdir(parents=True,exist_ok=True); out_path.write_text('\n'.join(lines))
    return {'with':{'real_agg':agg_w,'real_per':per_w,'syn_agg':syn_w,'runs':runs_with}, 'without':{'real_agg':agg_wo,'real_per':per_wo,'syn_agg':syn_wo,'runs':runs_without}}

def val_real_clips(run_dir):
    p=run_dir/'val_predictions.json'
    if p.exists():
        clips=load_preds(p)
    else:
        # compute from saved model - but need to reconstruct split; handle as needed
        raise FileNotFoundError(f'missing val predictions: {p}')
    return [c for c in clips if c.get('is_real')]


def threshold_report_for_runs(runs, label):
    # runs: list from run_report
    rows=[]
    per_run=[]
    for rr in runs:
        rd=Path(rr['run_dir'])
        val_real=val_real_clips(rd)
        test_real=rr['real_clips']
        cur=CUR_THR
        # current thresholds applied to test
        cur_m=metrics_for_clips(test_real, cur)
        chosen={}
        chosen_m_clips_metrics=None
        for name in THREAT:
            chosen[name]=select_threshold(val_real, name, max_fa_rate=0.05)
        chosen_thr={name:chosen[name]['threshold'] for name in THREAT}
        # also keep vehicle/ambient as current default? node never alerts for them anyway
        chosen_thr_full={'gunshot':chosen_thr['gunshot'],'chainsaw':chosen_thr['chainsaw'],'vehicle':CUR_THR['vehicle'],'ambient':CUR_THR['ambient']}
        chosen_m=metrics_for_clips(test_real, chosen_thr_full)
        row={'run':rr['run'],'seed':rr['seed'],
             'current':{n:{'threshold':CUR_THR[n],'true_alerts':cur_m['alerts'][n]['true_alerts'],'false_alerts':cur_m['alerts'][n]['false_alerts'],'alerts':cur_m['alerts'][n]['alerts'],'precision':cur_m['alerts'][n]['precision'],'alert_recall':cur_m['alerts'][n]['alert_recall'],'support':cur_m['alerts'][n]['support']} for n in THREAT},
             'chosen_on_val':chosen,
             'chosen_on_test':{n:{'threshold':chosen_thr[n],'true_alerts':chosen_m['alerts'][n]['true_alerts'],'false_alerts':chosen_m['alerts'][n]['false_alerts'],'alerts':chosen_m['alerts'][n]['alerts'],'precision':chosen_m['alerts'][n]['precision'],'alert_recall':chosen_m['alerts'][n]['alert_recall'],'support':chosen_m['alerts'][n]['support']} for n in THREAT},
             'val_real_n':len(val_real),'test_real_n':len(test_real)}
        per_run.append(row)
    return per_run


def threshold_markdown(per_run, title):
    lines=[f'# {title}','',f'Generated: {now()}','',
           'Rule (fixed in advance): for each run, choose gunshot/chainsaw threshold on that run\'s REAL validation clips only as the highest recall with at most 5% false alerts on non-threat real validation clips. Tie-break: lower false-alert rate, higher precision, lower threshold. Applied once to test clips. Node never alerts for vehicle/ambient.','']
    for name in THREAT:
        lines += [f'## {name.capitalize()}','',markdown_table(['run','current_thr','current_TA','current_FA','current_prec','current_recall','val_chosen_thr','val_FA_rate','val_recall','val_constraint_ok','test_TA@chosen','test_FA@chosen','test_prec@chosen','test_recall@chosen','support_test'],[])]
        # rebuild table properly
    # easier: build per class
    out=[f'# {title}','',f'Generated: {now()}','',
         'Rule (fixed in advance): for each run, choose gunshot/chainsaw threshold on that run\'s REAL validation clips only as the highest recall with at most 5% false alerts on non-threat real validation clips. Tie-break: lower false-alert rate, higher precision, lower threshold. Applied once to test clips. Node never alerts for vehicle/ambient.','']
    for name in THREAT:
        rows=[]
        for r in per_run:
            c=r['current'][name]; v=r['chosen_on_val'][name]; t=r['chosen_on_test'][name]
            rows.append([r['run'], f"{c['threshold']:.2f}", c['true_alerts'], c['false_alerts'], fmt_pct(c['precision']), fmt_pct(c['alert_recall']),
                         f"{v['threshold']:.3f}", fmt_pct(v['fa_rate']), fmt_pct(v['recall']), 'yes' if v['constraint_satisfied'] else 'NO',
                         t['true_alerts'], t['false_alerts'], fmt_pct(t['precision']), fmt_pct(t['alert_recall']), t['support']])
        out += [f'## {name.capitalize()}', '', markdown_table(['run','cur_thr','cur_TA','cur_FA','cur_prec','cur_recall','val_thr','val_FA_rate(non-threat)','val_recall','constraint_ok','test_TA','test_FA','test_prec','test_recall','support'], rows), '']
        # totals
        tot_cur_ta=sum(r['current'][name]['true_alerts'] for r in per_run)
        tot_cur_fa=sum(r['current'][name]['false_alerts'] for r in per_run)
        tot_cur_a=sum(r['current'][name]['alerts'] for r in per_run)
        tot_ch_ta=sum(r['chosen_on_test'][name]['true_alerts'] for r in per_run)
        tot_ch_fa=sum(r['chosen_on_test'][name]['false_alerts'] for r in per_run)
        tot_ch_a=sum(r['chosen_on_test'][name]['alerts'] for r in per_run)
        sup=sum(r['current'][name]['support'] for r in per_run)
        out += [f"Pooled (sum over runs): current TA/FA/alerts/support = {tot_cur_ta}/{tot_cur_fa}/{tot_cur_a}/{sup}, precision={fmt_pct(tot_cur_ta/tot_cur_a if tot_cur_a else None)}; chosen-on-val TA/FA/alerts/support = {tot_ch_ta}/{tot_ch_fa}/{tot_ch_a}/{sup}, precision={fmt_pct(tot_ch_ta/tot_ch_a if tot_ch_a else None)}", '']
    return '\n'.join(out)

def leakage_report(runs_by_exp, out_path):
    # cross-dataset Freesound ID overlaps
    overlap=overlap_info()
    lines=['# Leakage / Shared-source audit','',f'Generated: {now()}','',
           '## Cross-dataset Freesound ID overlap (by source metadata)', '',
           f"- ESC-50 src_file IDs: {overlap['esc_freesound_ids']}",
           f"- UrbanSound8K fsID (derived from slice_file_name prefix; UrbanSound8K.csv in this copy has no fsID column): {overlap['us_freesound_ids']}",
           f"- FSC22 numeric source-prefix IDs (candidate only): {overlap['fsc_source_numeric_ids']}",
           f"- ESC-50 ∩ UrbanSound8K overlap IDs: {overlap['esc_us_overlap_count']}",
           f"- ESC-50 ∩ FSC22 overlap IDs: {overlap['esc_fsc_overlap_count']}",
           f"- UrbanSound8K ∩ FSC22 overlap IDs: {overlap['us_fsc_overlap_count']}",
           '', f"ESC-50 ∩ US8K overlapping Freesound IDs (sample up to 50): {overlap['esc_us_overlap_ids'][:50]}", '',
           f"ESC-50 ∩ FSC22 overlapping IDs: {overlap['esc_fsc_overlap_ids'][:50]}", '',
           f"US8K ∩ FSC22 overlapping IDs: {overlap['us_fsc_overlap_ids'][:50]}", '',
           f"FSC22 match note: {overlap['fsc_match_note']}", '',
           '## Per-run test clips whose Freesound/source ID appears in train or val (same run)', '',
           'A clip is counted as leakage-risk if its Freesound/source ID appears in any training or validation clip in the same run (including across datasets where Freesound IDs match). Synthetic clips excluded.', '']
    # For each run we need train/val clip ids too. We don't have train_predictions saved, but we have meta in split? no. But we have test_predictions and val_predictions and we know training used rest.
    # We can identify from result? no. But we can reconstruct from dataset manifests + fold assignments deterministically (and we have code). Easier: use saved val_predictions + test_predictions; for train membership, reconstruct by loading datasets and applying same split logic? That's cheap enough (no model inference). 
    # But easier to use the split_composition? no ids. We'll reconstruct.
    return overlap, lines


_REAL_CACHE={}
def _get_real(exp_name, esc50,us8k,fsc22):
    # v1/v2 confirmations for exp5 use exp5 real caps
    if exp_name.startswith('exp5_v1') or exp_name.startswith('exp5_v2'):
        key=('exp5',str(esc50),str(us8k),str(fsc22),400,None)
    elif exp_name.startswith('exp2_'):
        key=('exp2',str(esc50),str(us8k),str(fsc22))
    elif exp_name.startswith('exp4_'):
        key=('exp4',str(esc50),str(us8k),str(fsc22),60,None)
    elif exp_name.startswith('exp5_'):
        key=('exp5',str(esc50),str(us8k),str(fsc22),400,None)
    else:
        key=('exp4',str(esc50),str(us8k),str(fsc22),60,None)
    if key in _REAL_CACHE: return _REAL_CACHE[key]
    if key[0]=='exp2':
        real={'esc': R.load_esc50_corpus(Path(esc50))[0]}
        fsc,_,_ = R.load_fsc22_corpus(Path(fsc22), max_per_category=None)
        R.assign_fsc22_folds(fsc,5,42)
        real['fsc']=fsc; real['us']=[]
    elif key[0]=='exp4':
        real=R.prepare_real_datasets(Path(esc50), Path(us8k), Path(fsc22), us8k_cap=60, fsc22_cap=None)
    else:
        real=R.prepare_real_datasets(Path(esc50), Path(us8k), Path(fsc22), us8k_cap=400, fsc22_cap=None)
    _REAL_CACHE[key]=real
    return real

def reconstruct_run_membership(exp_name, run, seed, base_cfg, dataset_cfg, esc50,us8k,fsc22):
    # returns dict of split -> list of clip identity dicts (real only) with freesound ids
    # no synthetic generation needed for leakage/membership; only real clips.
    real=_get_real(exp_name,esc50,us8k,fsc22)
    if exp_name.startswith('exp2_'):
        samples=list(real['esc'])+list(real['fsc'])
        k=run
        esc_test=[R.fold_for_run(k,5)]; esc_val=[R.next_fold(esc_test[0],5)]
        fsc_test=[R.fold_for_run(k,5)]; fsc_val=[R.next_fold(fsc_test[0],5)]
        test_mask=np.array([(s.source.startswith('ESC-50:') and s.fold in esc_test) or (s.source.startswith('FSC22:') and s.fold in fsc_test) for s in samples])
        val_mask=np.array([(s.source.startswith('ESC-50:') and s.fold in esc_val) or (s.source.startswith('FSC22:') and s.fold in fsc_val) for s in samples])
    elif exp_name.startswith('exp4_'):
        samples=list(real['esc'])+list(real['us'])+list(real['fsc'])
        k=run
        us_test=R.fold_for_run(k,10); us_val=R.next_fold(us_test,10)
        esc_test=R.fold_for_run(k,5); esc_val=R.next_fold(esc_test,5)
        fsc_test=R.fold_for_run(k,5); fsc_val=R.next_fold(fsc_test,5)
        test_mask=np.array([(s.source.startswith('UrbanSound8K:') and s.fold==us_test) or (s.source.startswith('ESC-50:') and s.fold==esc_test) or (s.source.startswith('FSC22:') and s.fold==fsc_test) for s in samples])
        val_mask=np.array([(s.source.startswith('UrbanSound8K:') and s.fold==us_val) or (s.source.startswith('ESC-50:') and s.fold==esc_val) or (s.source.startswith('FSC22:') and s.fold==fsc_val) for s in samples])
    elif exp_name.startswith('exp5_'):
        samples=list(real['esc'])+list(real['us'])+list(real['fsc'])
        k=run
        us_test=R.two_fold_slice(k,10); us_val=[R.next_fold(us_test[-1],10)]
        esc_test=[R.fold_for_run(k,5)]; esc_val=[R.next_fold(esc_test[0],5)]
        fsc_test=R.two_fold_slice(k,5); fsc_val=[R.next_fold(fsc_test[-1],5)]
        test_mask=np.array([(s.source.startswith('UrbanSound8K:') and s.fold in us_test) or (s.source.startswith('ESC-50:') and s.fold in esc_test) or (s.source.startswith('FSC22:') and s.fold in fsc_test) for s in samples])
        val_mask=np.array([(s.source.startswith('UrbanSound8K:') and s.fold in us_val) or (s.source.startswith('ESC-50:') and s.fold in esc_val) or (s.source.startswith('FSC22:') and s.fold in fsc_val) for s in samples])
    else:
        raise ValueError(exp_name)
    out={'train':[],'val':[],'test':[]}
    for i,s in enumerate(samples):
        part='test' if test_mask[i] else ('val' if val_mask[i] else 'train')
        clip={'source':s.source,'recording_id':s.recording_id,'fold':s.fold,'is_real':bool(s.is_real),'true_label':int(s.label),'true_name':CLASSES[int(s.label)]}
        clip['freesound']=freesound_id_for_clip(clip)
        out[part].append(clip)
    return out

def leakage_for_run(exp_name, run, seed, base_cfg, dataset_cfg, esc50,us8k,fsc22, test_clips):
    mem=reconstruct_run_membership(exp_name, run, seed, base_cfg, dataset_cfg, esc50,us8k,fsc22)
    # build train+val freesound id set (real only)
    trainval_ids=defaultdict(list)
    for part in ['train','val']:
        for c in mem[part]:
            if c['is_real'] and c['freesound'] and c['freesound'].get('id'):
                trainval_ids[str(c['freesound']['id'])].append({'part':part,'dataset':c['freesound'].get('dataset'),'file':c.get('recording_id')})
    leaky=[]; clean=[]
    for c in test_clips:
        if not c.get('is_real'):
            clean.append(c); continue
        fs=freesound_id_for_clip(c)
        fid=str(fs['id']) if fs and fs.get('id') else None
        if fid and fid in trainval_ids:
            leaky.append({'clip':c,'freesound_id':fid,'trainval_matches':trainval_ids[fid]})
        else:
            clean.append(c)
    return {'n_test_real':sum(1 for c in test_clips if c.get('is_real')),'n_leaky':len(leaky),'n_clean_real':sum(1 for c in clean if c.get('is_real')),'leaky':leaky,'clean_real':[c for c in clean if c.get('is_real')]}


def ensure_no_norm_predictions_for_arm_b(exp_name, base_cfg, dataset_cfg, esc50,us8k,fsc22):
    for rd in get_run_dirs(exp_name):
        ensure_no_norm_predictions(rd, base_cfg, dataset_cfg, esc50,us8k,fsc22)


def evaluate_runs(exp_name, pred_name='test_predictions.json'):
    return run_report(exp_name, None, pred_name)


def common_clip_keys(runs):
    # per run key set
    return [set(clip_key(c) for c in rr['real_clips']) for rr in runs]


def ablation_same_clips_note(baseline_runs, variant_runs):
    notes=[]
    for b,v in zip(baseline_runs, variant_runs):
        kb=set(clip_key(c) for c in b['real_clips'])
        kv=set(clip_key(c) for c in v['real_clips'])
        notes.append({'run':b['run'],'baseline_real_n':len(kb),'variant_real_n':len(kv),'same':kb==kv,'missing_from_variant':len(kb-kv),'extra_in_variant':len(kv-kb)})
    return notes

