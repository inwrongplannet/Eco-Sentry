#!/usr/bin/env python3
from __future__ import annotations
import json, os, csv, math, zipfile, subprocess
from pathlib import Path
from collections import defaultdict
import numpy as np

import rescore_real_only as S
from ecosentry.config import EcoSentryConfig, DatasetConfig

REPO=Path(__file__).resolve().parents[1]
ART=REPO/'artifacts_corrected'
OUT=REPO/'results'/'rescored'
OUT.mkdir(parents=True, exist_ok=True)
base_cfg=EcoSentryConfig(); dataset_cfg=DatasetConfig()
ESC50='/Users/kavyaanimi/Downloads/ECOO/datasets/ESC-50'
US8K='/Users/kavyaanimi/Downloads/ECOO/datasets/UrbanSound8K'
FSC22='/Users/kavyaanimi/Downloads/ECOO/datasets/FSC22_new'
CLASSES=S.CLASSES
THREAT=S.THREAT

def save_json(p,obj): p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(obj,indent=2,ensure_ascii=False))
def fmt_pct(x,d=2): 
    return 'n/a' if x is None else f'{x*100:.{d}f}%'
def fmt_ms(m,d=2):
    if m is None or m.get('mean') is None: return 'n/a'
    return f"{m['mean']*100:.{d}f}% ± {m['std']*100:.{d}f}% (n={m['n']})"

# 1. Ensure missing Arm B no-norm predictions (inference only)
print('ensuring arm b no-norm predictions...')
for exp in ['exp2_arm_b','exp5_arm_b']:
    S.ensure_no_norm_predictions_for_arm_b(exp, base_cfg, dataset_cfg, ESC50,US8K,FSC22)
print('ok')

reports={}
# 2. main experiments
exps=[('exp2_arm_a','EXP-2 Arm A'),('exp2_arm_b','EXP-2 Arm B'),('exp4_arm_a','EXP-4 Arm A'),('exp4_arm_b','EXP-4 Arm B'),('exp5_arm_a','EXP-5 Arm A (NON-STANDARD 2-fold test slices)'),('exp5_arm_b','EXP-5 Arm B (NON-STANDARD 2-fold test slices)')]
all_runs={}
for exp,title in exps:
    runs=S.run_report(exp,'A')
    all_runs[exp]=runs
    if 'arm_b' in exp:
        rep=S.write_arm_b_report(exp, title, OUT/f'{exp}_real_only.md', base_cfg, dataset_cfg, ESC50,US8K,FSC22)
    else:
        rep=S.write_exp_rescore(title, runs, 'A', OUT/f'{exp}_real_only.md')
    reports[exp]=rep
    print('wrote', exp)

# 3. combined headline summary
lines=['# Real-only rescored summary','',f'Generated: {S.now()}','',
 'Headline metrics are **real clips only**. Synthetic results are shown separately in per-exp files. No retraining performed; rescored from saved per-clip predictions (and saved models only for missing Arm B no-norm inference).','',
 '## Headline (real-only, pooled over runs; mean±std over runs)', '',
 S.markdown_table(['exp','accuracy','macro_f1','gunshot recall','chainsaw recall','gunshot true/false alerts','chainsaw true/false alerts','pooled real n'], [])]
rows=[]
def get_real_agg(exp, which='real_agg'):
    rep=reports[exp]
    if 'with' in rep: # arm B
        return rep['without']['real_agg'], rep['with']['real_agg'], rep['without']['syn_agg'], rep['with']['syn_agg']
    return rep['real_agg'], None, rep['syn_agg'], None
# build table manually
summary_rows=[]
for exp,title in exps:
    rep=reports[exp]
    if 'with' in rep:
        # show without density as headline for Arm B? instruction says "report real-only results both..." but headline real-only overall - be explicit
        agg=rep['without']['real_agg']
        label=title+' (no forced density on test)'
        agg2=rep['with']['real_agg']
        label2=title+' (forced density on test)'
        for lab,a in [(label,agg),(label2,agg2)]:
            if not a: continue
            summary_rows.append([lab, fmt_ms(a['accuracy']), fmt_ms(a['macro_f1']), fmt_ms(a['per_class']['gunshot']['recall']), fmt_ms(a['per_class']['chainsaw']['recall']),
                                 f"{a['alerts']['gunshot']['true_alerts_total']}/{a['alerts']['gunshot']['false_alerts_total']}", f"{a['alerts']['chainsaw']['true_alerts_total']}/{a['alerts']['chainsaw']['false_alerts_total']}", a['pooled_n']])
    else:
        a=rep['real_agg']
        summary_rows.append([title, fmt_ms(a['accuracy']), fmt_ms(a['macro_f1']), fmt_ms(a['per_class']['gunshot']['recall']), fmt_ms(a['per_class']['chainsaw']['recall']),
                             f"{a['alerts']['gunshot']['true_alerts_total']}/{a['alerts']['gunshot']['false_alerts_total']}", f"{a['alerts']['chainsaw']['true_alerts_total']}/{a['alerts']['chainsaw']['false_alerts_total']}", a['pooled_n']])
lines = lines[:-1] + [S.markdown_table(['exp','accuracy','macro_f1','gunshot recall','chainsaw recall','gunshot true/false alerts','chainsaw true/false alerts','pooled real n'], summary_rows), '']
# pooled confusion matrices
lines += ['## Pooled real-only confusion matrices','']
for exp,title in exps:
    rep=reports[exp]
    if 'with' in rep:
        for label,key in [('without forced density on test', 'without'), ('with forced density on test', 'with')]:
            a=rep[key]['real_agg']
            lines += [f'### {title} — {label}', '', S.cm_md(a['pooled_confusion_matrix']), '']
    else:
        a=rep['real_agg']
        lines += [f'### {title}', '', S.cm_md(a['pooled_confusion_matrix']), '']
(OUT/'01_real_only_summary.md').write_text('\n'.join(lines))
print('summary')

# 4. alerts report
alines=['# Alerts (real clips only, gunshot/chainsaw only)','',f'Generated: {S.now()}','',
 'Node never alerts for vehicle or ambient. Counts are real test clips only, pooled over runs; precision/recall also shown as mean±std over runs.', 'Current thresholds: gunshot=0.90, chainsaw=0.80 (vehicle/ambient not alerted).','']
arows=[]
for exp,title in exps:
    rep=reports[exp]
    variants=[('real-only', rep['real_agg'])] if 'real_agg' in rep else [('no forced density on test', rep['without']['real_agg']), ('forced density on test', rep['with']['real_agg'])]
    for vlabel,a in variants:
        for name in THREAT:
            al= a['alerts'][name]
            arows.append([title, vlabel, name, al['true_alerts_total'], al['false_alerts_total'], al['alerts_total'], fmt_pct(al['true_alerts_total']/al['alerts_total'] if al['alerts_total'] else None), fmt_ms(al['alert_recall']), fmt_ms(al['precision']), al['support_total']])
alines += [S.markdown_table(['exp','variant','class','true_alerts','false_alerts','alerts_total','pooled_precision','alert_recall(mean±std)','precision(mean±std)','support_total'], arows), '']
(OUT/'04_alerts_real_only.md').write_text('\n'.join(alines))
print('alerts')

# 5. threshold report
tlines=['# Threshold selection (real validation clips only)','',f'Generated: {S.now()}','',
 'Rule (fixed in advance): for each run, choose gunshot/chainsaw threshold on that run\'s REAL validation clips only as the highest recall with at most 5% false alerts on non-threat real validation clips. Tie-break: lower false-alert rate, higher precision, lower threshold. Applied once to test clips. If no threshold satisfies the 5% constraint, choose minimum false-alert rate then highest recall then higher precision then lower threshold (marked constraint_ok=NO).','']
for exp,title in [('exp2_arm_a','EXP-2 Arm A'),('exp4_arm_a','EXP-4 Arm A'),('exp5_arm_a','EXP-5 Arm A')]:
    runs=all_runs[exp]
    per=S.threshold_report_for_runs(runs, title)
    save_json(OUT/f'thresholds_{exp}.json', per)
    tlines.append(S.threshold_markdown(per, title))
    tlines.append('')
# also report Arm B? user says "for each run..." - do for main A/B? do for all arms
for exp,title in [('exp2_arm_b','EXP-2 Arm B'),('exp4_arm_b','EXP-4 Arm B'),('exp5_arm_b','EXP-5 Arm B')]:
    runs=all_runs[exp]
    per=S.threshold_report_for_runs(runs, title)
    save_json(OUT/f'thresholds_{exp}.json', per)
    tlines.append(S.threshold_markdown(per, title))
    tlines.append('')
(OUT/'05_thresholds.md').write_text('\n'.join(tlines))
print('thresholds')

# 6. ablations rescored
print('ablations...')
baseline_runs=all_runs['exp4_arm_a']
ablation_exps=[('V1_no_synth','exp4_v1_no_synth'),('V2_synth_only','exp4_v2_synth_only'),('V3_no_aug','exp4_v3_no_aug'),('V4_no_bandpass','exp4_v4_no_bandpass'),('V5 forced density (EXP4 Arm B)','exp4_arm_b')]
ab_rows=[]
ab_detail={'baseline':'exp4_arm_a','variants':{}}
# baseline
bagg, bper = S.summarize_runs(baseline_runs,'real')
ab_rows.append(['Baseline EXP4 Arm A (real-only)', fmt_ms(bagg['accuracy']), fmt_ms(bagg['macro_f1']), fmt_ms(bagg['per_class']['gunshot']['recall']), fmt_ms(bagg['per_class']['chainsaw']['recall']), bagg['alerts']['gunshot']['true_alerts_total'], bagg['alerts']['gunshot']['false_alerts_total'], bagg['alerts']['chainsaw']['true_alerts_total'], bagg['alerts']['chainsaw']['false_alerts_total'], bagg['pooled_n']])
abl_lines=['# 08 Ablations rescored (real clips only)','',f'Generated: {S.now()}','',
 'Baseline and V1-V5 scored on real test clips only. Node never alerts for vehicle/ambient.','',
 '## Clip-set note (before rescoring)','']
for name, exp in ablation_exps:
    runs=S.run_report(exp,'A')
    all_runs[exp]=runs
    notes=S.ablation_same_clips_note(baseline_runs, runs)
    all_same=all(n['same'] for n in notes)
    # also show which clips variant was scored on before (from manifest/summary) - state clearly
    abl_lines.append(f"- {name} ({exp}): same real test clip set as baseline per run = {all_same}. " + ('' if all_same else f"diffs={notes}"))
    agg, per = S.summarize_runs(runs,'real')
    ab_rows.append([name, fmt_ms(agg['accuracy']), fmt_ms(agg['macro_f1']), fmt_ms(agg['per_class']['gunshot']['recall']), fmt_ms(agg['per_class']['chainsaw']['recall']), agg['alerts']['gunshot']['true_alerts_total'], agg['alerts']['gunshot']['false_alerts_total'], agg['alerts']['chainsaw']['true_alerts_total'], agg['alerts']['chainsaw']['false_alerts_total'], agg['pooled_n']])
    ab_detail['variants'][name]={'exp':exp,'aggregate':agg,'same_clipset_as_baseline':all_same,'clipset_notes':notes}
    # per-variant detail
    save_json(OUT/f'ablation_{exp}_real_only.json', {'aggregate':agg,'per_run':per})

abl_lines += ['','## Real-only metrics (headline)','','',S.markdown_table(['variant','accuracy','macro_f1','gunshot_recall','chainsaw_recall','gun_true_alerts','gun_false_alerts','saw_true_alerts','saw_false_alerts','pooled_real_n'], ab_rows), '']
# exceeds baseline std check
bacc=bagg['accuracy']; bf1=bagg['macro_f1']; bgun=bagg['per_class']['gunshot']['recall']
abl_lines += ['## Deviation vs baseline (real-only)', '', S.markdown_table(['variant','d_acc(pp)','d_macro_f1(pp)','d_gunshot_recall(pp)','exceeds baseline std?'], [])]
# rebuild
drows=[]
needs_exp5=[]
for name, exp in ablation_exps:
    agg=ab_detail['variants'][name]['aggregate']
    da=(agg['accuracy']['mean']-bacc['mean'])*100
    df=(agg['macro_f1']['mean']-bf1['mean'])*100
    dg=(agg['per_class']['gunshot']['recall']['mean']-bgun['mean'])*100
    ex = (abs(agg['accuracy']['mean']-bacc['mean']) > (bacc['std'] or 0)) or (abs(agg['macro_f1']['mean']-bf1['mean']) > (bf1['std'] or 0)) or (abs(agg['per_class']['gunshot']['recall']['mean']-bgun['mean']) > (bgun['std'] or 0))
    if ex: needs_exp5.append(name)
    drows.append([name, f'{da:+.2f}', f'{df:+.2f}', f'{dg:+.2f}', 'YES' if ex else 'no'])
abl_lines = abl_lines[:-1] + [S.markdown_table(['variant','d_acc(pp)','d_macro_f1(pp)','d_gunshot_recall(pp)','exceeds baseline std?'], drows), '']
abl_lines += [f"Variants needing EXP-5 confirmation (not run): {needs_exp5 if needs_exp5 else 'none'}", '', 'V5 is EXP-4 Arm B (forced density) rescored on real clips; EXP-5 Arm B also reported separately.', '']
(OUT/'06_ablations_real_only.md').write_text('\n'.join(abl_lines))
save_json(OUT/'ablations_detail.json', ab_detail)
print('ablations')

# 7. leakage
print('leakage...')
overlap, leak_lines = S.leakage_report(all_runs, OUT/'02_leakage.md')
# per-run leakage for all relevant exps
# include all exps that have real test clips
leak_rows=[]
leak_details=[]
# use one representative exp per protocol? but need per run as stated. Do for all 6 main exps + ablations.
target_exps=exps + [('exp4_v1_no_synth','EXP-4 V1'),('exp4_v2_synth_only','EXP-4 V2'),('exp4_v3_no_aug','EXP-4 V3'),('exp4_v4_no_bandpass','EXP-4 V4'),('exp5_v1_no_synth','EXP-5 V1 confirm'),('exp5_v2_synth_only','EXP-5 V2 confirm')]
for exp,title in target_exps:
    runs=all_runs.get(exp) or S.run_report(exp,'A')
    all_runs.setdefault(exp,runs)
    for rr in runs:
        # reconstruct membership and check
        mem=S.reconstruct_run_membership(exp, rr['run'], rr['seed'], base_cfg, dataset_cfg, ESC50,US8K,FSC22)
        trainval_ids={}
        for part in ['train','val']:
            for c in mem[part]:
                if c['is_real'] and c['freesound'] and c['freesound'].get('id'):
                    trainval_ids.setdefault(str(c['freesound']['id']),[]).append({'part':part,'dataset':c['freesound'].get('dataset'),'file':c.get('recording_id')})
        leaky=[]; clean=[]
        for c in rr['real_clips']:
            fs=S.freesound_id_for_clip(c)
            fid=str(fs['id']) if fs and fs.get('id') else None
            if fid and fid in trainval_ids:
                leaky.append({'clip_key':S.clip_key(c),'freesound_id':fid,'source':c.get('source'),'recording_id':c.get('recording_id'),'true':c.get('true_name'),'pred':c.get('pred_name'),'matches':trainval_ids[fid][:3]})
            else:
                clean.append(c)
        # compute metrics without leaky clips
        clean_metrics=S.metrics_for_clips(clean)
        full_metrics=S.metrics_for_clips(rr['real_clips'])
        leak_rows.append([exp, rr['run'], rr['seed'], full_metrics['n'] if full_metrics else 0, len(leaky), clean_metrics['n'] if clean_metrics else 0, fmt_pct(full_metrics['accuracy']) if full_metrics else 'n/a', fmt_pct(clean_metrics['accuracy']) if clean_metrics else 'n/a', fmt_pct(full_metrics['macro_f1']) if full_metrics else 'n/a', fmt_pct(clean_metrics['macro_f1']) if clean_metrics else 'n/a'])
        leak_details.append({'exp':exp,'run':rr['run'],'seed':rr['seed'],'n_test_real':full_metrics['n'] if full_metrics else 0,'n_leaky':len(leaky),'n_clean':clean_metrics['n'] if clean_metrics else 0,'leaky':leaky,'full_metrics':full_metrics,'clean_metrics':clean_metrics})
    print('leakage done', exp)

leak_lines += [S.markdown_table(['exp','run','seed','n_test_real','n_leaky_freesound_overlap','n_clean','acc_full','acc_clean','macro_f1_full','macro_f1_clean'], leak_rows), '']
# summary by exp
leak_lines += ['## Summary by exp (mean±std over runs)', '']
# aggregate
byexp=defaultdict(list)
for d in leak_details: byexp[d['exp']].append(d)
srows=[]
for exp,_ in target_exps:
    ds=byexp.get(exp,[])
    if not ds: continue
    srows.append([exp, len(ds), sum(d['n_leaky'] for d in ds), f"{np.mean([d['n_leaky'] for d in ds]):.2f}", fmt_pct(np.mean([d['full_metrics']['accuracy'] for d in ds if d['full_metrics']])), fmt_pct(np.mean([d['clean_metrics']['accuracy'] for d in ds if d['clean_metrics']])), fmt_pct(np.mean([d['full_metrics']['macro_f1'] for d in ds if d['full_metrics']])), fmt_pct(np.mean([d['clean_metrics']['macro_f1'] for d in ds if d['clean_metrics']]))])
leak_lines += [S.markdown_table(['exp','runs','total_leaky_clips','mean_leaky/run','mean_acc_full','mean_acc_clean','mean_f1_full','mean_f1_clean'], srows), '']
(OUT/'02_leakage.md').write_text('\n'.join(leak_lines))
save_json(OUT/'leakage_details.json', leak_details)
print('leakage')

# 8. timing/epochs
trows=[]
for exp,title in target_exps:
    runs=all_runs.get(exp) or S.run_report(exp,'A')
    for rr in runs:
        r=rr['result']
        trows.append([exp, rr['run'], rr['seed'], r.get('train_seconds'), r.get('epochs_run'), r.get('best_epoch'), r.get('best_val_loss')])
(OUT/'07_timing_epochs.md').write_text('\n'.join(['# Timing / epochs','',f'Generated: {S.now()}','',S.markdown_table(['exp','run','seed','train_seconds','epochs_run','best_epoch','best_val_loss'], trows),'']))
save_json(OUT/'timing_epochs.json', trows)
print('timing')

# 9. per-clip prediction CSVs
pred_dir=OUT/'per_clip_predictions'
pred_dir.mkdir(parents=True, exist_ok=True)
for exp,title in target_exps:
    runs=all_runs.get(exp) or S.run_report(exp,'A')
    for rr in runs:
        for split_name, fname in [('test','test_predictions.json'),('val','val_predictions.json')]:
            p=ART/exp/f"run_{rr['run']}"/fname
            if not p.exists(): continue
            clips=S.load_preds(p)
            out=pred_dir/f'{exp}_run{rr["run"]}_{split_name}.csv'
            with open(out,'w',newline='') as f:
                w=csv.DictWriter(f, fieldnames=['exp','run','split','is_real','source','recording_id','fold','true_label','true_name','pred_label','pred_name','confidence','p_gunshot','p_chainsaw','p_vehicle','p_ambient','alert_current_threshold'])
                w.writeheader()
                for c in clips:
                    probs=c.get('probs',{})
                    pred=c.get('pred_name')
                    thr=S.CUR_THR.get(pred, S.DEFAULT_THR)
                    alert = pred in S.THREAT and c.get('confidence',0)>thr
                    w.writerow({'exp':exp,'run':rr['run'],'split':split_name,'is_real':c.get('is_real'),'source':c.get('source'),'recording_id':c.get('recording_id'),'fold':c.get('fold'),'true_label':c.get('true_label'),'true_name':c.get('true_name'),'pred_label':c.get('pred_label'),'pred_name':pred,'confidence':c.get('confidence'),'p_gunshot':probs.get('gunshot'),'p_chainsaw':probs.get('chainsaw'),'p_vehicle':probs.get('vehicle'),'p_ambient':probs.get('ambient'),'alert_current_threshold':alert})
        # arm b no-norm
        p=ART/exp/f"run_{rr['run']}"/'test_predictions_no_norm.json'
        if p.exists():
            clips=S.load_preds(p)
            out=pred_dir/f'{exp}_run{rr["run"]}_test_no_norm.csv'
            with open(out,'w',newline='') as f:
                w=csv.DictWriter(f, fieldnames=['exp','run','split','is_real','source','recording_id','fold','true_label','true_name','pred_label','pred_name','confidence','p_gunshot','p_chainsaw','p_vehicle','p_ambient','alert_current_threshold'])
                w.writeheader()
                for c in clips:
                    probs=c.get('probs',{}); pred=c.get('pred_name'); thr=S.CUR_THR.get(pred,S.DEFAULT_THR)
                    alert = pred in S.THREAT and c.get('confidence',0)>thr
                    w.writerow({'exp':exp,'run':rr['run'],'split':'test_no_norm','is_real':c.get('is_real'),'source':c.get('source'),'recording_id':c.get('recording_id'),'fold':c.get('fold'),'true_label':c.get('true_label'),'true_name':c.get('true_name'),'pred_label':c.get('pred_label'),'pred_name':pred,'confidence':c.get('confidence'),'p_gunshot':probs.get('gunshot'),'p_chainsaw':probs.get('chainsaw'),'p_vehicle':probs.get('vehicle'),'p_ambient':probs.get('ambient'),'alert_current_threshold':alert})
print('csvs')

# 10. update PROGRESS
prog = REPO/'results'/'PROGRESS.md'
old = prog.read_text() if prog.exists() else ''
prog.write_text(old + f"""

## Rescore update ({S.now()})
- All original runs complete (93 result.json files). Final summary regenerated (`results/09_final_summary.md`).
- Real-only rescored reports written to `results/rescored/` (no retraining).
- Missing Arm B no-norm test predictions computed from saved models for EXP-2 Arm B and EXP-5 Arm B (inference only).
- Leakage audit: ESC-50 src_file ∩ UrbanSound8K fsID overlap checked; FSC22 numeric source prefix checked (candidate Freesound ID match, not confirmed by external metadata).
- Thresholds selected on REAL validation clips only (rule fixed in advance: highest recall with <=5% FA on non-threat real val clips; tie-break lower FA, higher precision, lower threshold). Applied once to test.
- Ablations rescored on real clips only; EXP-5 confirmations NOT run.
- See `results/rescored/01_real_only_summary.md` and siblings.
""")
print('progress')
