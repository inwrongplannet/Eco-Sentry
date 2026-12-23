# 09 Final Summary

Generated: 2026-12-23 12:19:41

## Scope
- Corrected rerun (fold-safe, leakage-safe, Arm A no forced density).
- Datasets: ESC-50, UrbanSound8K, FSC-22 (deterministic recording-grouped 5-fold assignment; no official FSC folds).
- One job at a time; per-run checkpoints/resume; per-clip predictions saved.

## Earlier figures (comparison only; NOT same method / NOT targets)
- Earlier (real-clips-only scoring but forced density, random splits, shared recordings): EXP-2 acc 57.7%; EXP-4 acc 59.3%, gunshot recall 6.8%; EXP-5 acc 78.6%, gunshot recall 70.5%.
- Same EXP-5 models without forced density: 60.1% acc, 4/414 real gunshots correct, 81 false gunshot alerts.
- Paper reported: 65.8%, 65.8%, 80.2%.

## EXP-2 Arm A
- accuracy: 78.13% ± 1.50% (n=5)
- macro_f1: 77.62% ± 1.57% (n=5)
- gunshot recall: 90.90% ± 2.22% (n=5) (support 333)
- gunshot alerts/false: 225/3

## EXP-4 Arm A
- accuracy: 74.29% ± 2.46% (n=10)
- macro_f1: 74.38% ± 2.48% (n=10)
- gunshot recall: 88.63% ± 4.68% (n=10) (support 717)
- gunshot alerts/false: 400/9

## EXP-5 Arm A (NON-STANDARD 2-fold test slices)
- accuracy: 73.38% ± 2.99% (n=5)
- macro_f1: 74.15% ± 3.13% (n=5)
- gunshot recall: 88.78% ± 5.32% (n=5) (support 1009)
- gunshot alerts/false: 475/28

## EXP-4 Arm B (forced density)
- accuracy: 68.05% ± 2.93% (n=10)
- macro_f1: 68.02% ± 3.18% (n=10)
- gunshot recall: 85.16% ± 5.63% (n=10) (support 717)
- gunshot alerts/false: 282/4

## EXP-5 Arm B (forced density)
- accuracy: 72.15% ± 2.40% (n=5)
- macro_f1: 71.66% ± 2.54% (n=5)
- gunshot recall: 82.47% ± 5.23% (n=5) (support 1009)
- gunshot alerts/false: 371/10

## Ablations
See `results/08_ablation.md`.

## Zero-shot / synthetic-only
See `results/03_synthetic_and_zero_shot.md`.

## Known limitations / unknowns
- FSC-22 has no official folds; deterministic recording-grouped assignment used (documented).
- EXP-5 uses non-standard 2-fold test slices for US8K and FSC-22 (documented).
- 16GB RAM machine borderline for EXP-5; any OOM/restarts recorded in PROGRESS/logs.
- Environment versions differ from requested pins (see 00_setup.md).
- Results should be interpreted with small/imbalanced real gunshot/chainsaw support and synthetic-vs-real domain shift.