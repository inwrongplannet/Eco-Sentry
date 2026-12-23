# PROGRESS

## Status
- Updated: 2026-12-21
- Branch: `fix/corrected-eval-rerun` (local, no push)
- Base commit: `ddf73d3e2bed784483b66692a2ed2eb0ac36392f`

## Done
- [x] 00_setup.md
- [x] 01_code_fixes.md
- [x] 02_split_check.md (manifest/fold assignments written)
- [ ] 03_synthetic_and_zero_shot.md (synthetic stage running)
- [ ] 04_exp2.md
- [ ] 05_exp4.md
- [ ] 06_exp5.md
- [ ] 07_arm_b.md
- [ ] 08_ablation.md
- [ ] 09_final_summary.md

## Running
- `synthetic` stage (synthetic-only + zero-shot EXP-1/EXP-3) started detached.
  - log: `artifacts_corrected/synthetic.log`
  - PID recorded at launch: see log header / `ps`.

## How to resume (detached, one job at a time)
From repo root (`/Users/kavyaanimi/Downloads/ECOO/Eco-Sentry`):
```bash
cd /Users/kavyaanimi/Downloads/ECOO/Eco-Sentry
# keep machine awake on mains power (macOS): caffeinate -dimsu &
# run stages sequentially (each skips completed runs)
nohup caffeinate -dimsu /Users/kavyaanimi/Downloads/ECOO/.venv/bin/python -u scripts/run_corrected_experiments.py --stage prep --out artifacts_corrected --results results > artifacts_corrected/prep.log 2>&1
nohup caffeinate -dimsu /Users/kavyaanimi/Downloads/ECOO/.venv/bin/python -u scripts/run_corrected_experiments.py --stage synthetic --out artifacts_corrected --results results > artifacts_corrected/synthetic.log 2>&1
nohup caffeinate -dimsu /Users/kavyaanimi/Downloads/ECOO/.venv/bin/python -u scripts/run_corrected_experiments.py --stage exp2 --out artifacts_corrected --results results > artifacts_corrected/exp2.log 2>&1
nohup caffeinate -dimsu /Users/kavyaanimi/Downloads/ECOO/.venv/bin/python -u scripts/run_corrected_experiments.py --stage exp4 --out artifacts_corrected --results results > artifacts_corrected/exp4.log 2>&1
nohup caffeinate -dimsu /Users/kavyaanimi/Downloads/ECOO/.venv/bin/python -u scripts/run_corrected_experiments.py --stage armb --out artifacts_corrected --results results > artifacts_corrected/armb.log 2>&1
nohup caffeinate -dimsu /Users/kavyaanimi/Downloads/ECOO/.venv/bin/python -u scripts/run_corrected_experiments.py --stage exp5 --out artifacts_corrected --results results > artifacts_corrected/exp5.log 2>&1
nohup caffeinate -dimsu /Users/kavyaanimi/Downloads/ECOO/.venv/bin/python -u scripts/run_corrected_experiments.py --stage ablations --out artifacts_corrected --results results > artifacts_corrected/ablations.log 2>&1
```
Notes: runner skips completed `result.json` per run and resumes mid-run training from `checkpoint.npz`. Run ONE stage at a time.

## Blockers / risks
- **RAM borderline**: 16 GB total; task states EXP-5 peaked 10.9 GB and a prior run was OOM-killed. Close other apps before EXP-5; monitor `memory_pressure`/Activity Monitor. If OOM occurs, record in PROGRESS and resume after freeing memory.
- Full EXP-4/EXP-5/ablations are long-running on CPU; this session cannot guarantee completion. Artifacts/logs are on disk for resume.
- Environment differs from requested versions (Python 3.13 / numpy 2.5.4 etc. in `.venv`); recorded in 00_setup.md.

## Time / completeness
- Only prep+smoke+synthetic-started so far. **Not finished**: EXP-2/4/5 Arm A, Arm B, ablations V1-V4/V5, and 09_final_summary.md remain.


## Rescore update (2026-12-23 18:23:26)
- All original runs complete (93 result.json files). Final summary regenerated (`results/09_final_summary.md`).
- Real-only rescored reports written to `results/rescored/` (no retraining).
- Missing Arm B no-norm test predictions computed from saved models for EXP-2 Arm B and EXP-5 Arm B (inference only).
- Leakage audit: ESC-50 src_file ∩ UrbanSound8K fsID overlap checked; FSC22 numeric source prefix checked (candidate Freesound ID match, not confirmed by external metadata).
- Thresholds selected on REAL validation clips only (rule fixed in advance: highest recall with <=5% FA on non-threat real val clips; tie-break lower FA, higher precision, lower threshold). Applied once to test.
- Ablations rescored on real clips only; EXP-5 confirmations NOT run.
- See `results/rescored/01_real_only_summary.md` and siblings.
