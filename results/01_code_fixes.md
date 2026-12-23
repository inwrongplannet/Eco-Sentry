# 01 Code Fixes

## Summary of issues fixed
1. **Real-audio leakage / mislabeled "real-only" (mixed==real).** Real loaders now set `is_real=True` and carry `fold` + `recording_id`. No split logic uses `forest=="mixed"` as "real".
2. **Forced 25% density in train/val/test (not matching live inference).** `apply_forest_normalization`/`prepare_dataset` now support `normalize=False` (Arm A, matches live inference). Arm B keeps forced density and is also scored without it on test.
3. **Random splits / fold leakage / no recording grouping.** New runner uses official ESC-50 folds (5) and UrbanSound8K folds (10). FSC-22 has no official folds: deterministic round-robin fold assignment by `recording_id` within class (seed=42, n_folds=5), logged. Splits are explicit masks by fold; no reshuffle across folds. Recording overlap asserted = 0 for train/val/test (real clips). Augmentation only on training split.
4. **Fixed seed only for corpus.** Run seed `41+k` drives synthetic corpus generation, synthetic split, augmentation, model init, and batch order (`SNNConfig.seed`, numpy/random seeds). Calibration indices for gain are deterministic and taken from training pool only.
5. **US8K per-category cap took first rows in file order.** New cap selects evenly across the 10 folds (seed=42), deterministic; reports per-fold per-category counts. FSC-22 cap uses same rule across its assigned folds.
6. **EXP-3 "gunshot recall 9.4%" was alert rate.** Reports now include both argmax recall/F1 and alert-rate metrics (thresholded alerts, true/false alerts) separately.
7. **FSC-22 mixing risk.** FSC-22 kept as separate dataset with `is_real`, `recording_id`, deterministic fold, and per-dataset breakdown; never mixed into synthetic. Source recording IDs are unique for mapped classes (verified).
8. **No mid-run checkpoint.** Added checkpoint save/load (weights, optimizer m/v/t/lr, RNG state, history, best params, patience, epoch) in `train_snn`; `run_training_stage` resumes from `checkpoint.npz`. Resume verified by smoke test.

## Code changes (diffstat)
(see `git diff --stat` on branch `fix/corrected-eval-rerun`)

### Files changed
- `ecosentry/synth.py` — `SynthSample` gains `is_real`, `fold`, `recording_id` (defaults keep old behavior).
- `scripts/esc50_loader.py` — sets `is_real=True, fold, recording_id=ESC-50:{filename}`.
- `scripts/urbansound8k_loader.py` — sets `is_real=True, fold, recording_id=US8K:{fsID|slice}`.
- `scripts/fsc22_loader.py` — sets `is_real=True, fold=None (assigned by runner), recording_id=FSC22:{Source File Name}`.
- `ecosentry/arch3_dataset.py` — `apply_forest_normalization(..., enabled=True)`; `prepare_dataset(..., normalize=True, augment=True)`; metadata records flags.
- `ecosentry/arch4_training.py` — checkpoint/resume support in `train_snn` (`checkpoint_path`, `resume`).
- `ecosentry/pipeline.py` — passes checkpoint path to `train_snn`.
- `ecosentry/arch1_audio.py` — `extract_mel_spectrogram(..., use_bandpass=True)` for V4 ablation.
- `scripts/run_corrected_experiments.py` — new corrected runner (fold-safe splits, per-dataset scoring, alerts, manifests, resumable per-run outputs).

## Smoke test
- Tiny end-to-end (real ESC/US8K/FSC22 subset + synth, 1 epoch, Arm A/no-norm): train/val/test split built with **0 recording overlap**; model trained; test metrics + per-clip predictions saved. (`artifacts_corrected/_smoke2`).
- Checkpoint resume test: 2-epoch run saved checkpoint; re-run with same config resumed and returned identical best-val-loss/epoch count.

## Notes / constraints honored
- No model/class/threshold/hyperparameter changes (except ablation variants). 
- No test-set tuning; calibration uses training-pool indices only.
- Arm A = no forced density (matches live inference). Arm B = forced density, scored both with/without on test.
