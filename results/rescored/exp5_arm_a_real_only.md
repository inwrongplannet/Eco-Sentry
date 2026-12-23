# EXP-5 Arm A (NON-STANDARD 2-fold test slices)

Generated: 2026-12-23 18:22:54

Headline = **real clips only**. Synthetic shown separately.


## Real-only (headline)

- accuracy: 64.46% ± 2.90% (n=5)
- macro_f1: 57.30% ± 4.16% (n=5)
- pooled_n: 3154

### Per-class (real-only, mean ± std over runs)

| class | precision | recall | f1 | support_total |
| --- | --- | --- | --- | --- |
| gunshot | 67.28% ± 7.33% (n=5) | 80.34% ± 8.23% (n=5) | 72.73% ± 4.96% (n=5) | 524 |
| chainsaw | 69.38% ± 9.68% (n=5) | 19.47% ± 6.98% (n=5) | 29.70% ± 9.42% (n=5) | 190 |
| vehicle | 67.92% ± 2.24% (n=5) | 68.98% ± 5.71% (n=5) | 68.30% ± 2.88% (n=5) | 1400 |
| ambient | 58.47% ± 4.18% (n=5) | 58.65% ± 4.70% (n=5) | 58.47% ± 3.90% (n=5) | 1040 |

### Alerts (real-only, gunshot/chainsaw only; node never alerts for vehicle/ambient)

| class | alert_recall(mean±std) | precision(mean±std) | true_alerts_total | false_alerts_total | alerts_total | support_total |
| --- | --- | --- | --- | --- | --- | --- |
| gunshot | 1.70% ± 0.90% (n=5) | 32.68% ± 22.24% (n=5) | 9 | 28 | 37 | 524 |
| chainsaw | 3.68% ± 4.88% (n=5) | 56.67% ± 46.67% (n=5) | 7 | 1 | 8 | 190 |

### Pooled confusion matrix (real-only, sum over runs)

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 421 | 0 | 70 | 33 |
| chainsaw | 12 | 37 | 28 | 113 |
| vehicle | 141 | 4 | 965 | 290 |
| ambient | 56 | 13 | 361 | 610 |

### Per-run (real-only)

| run | seed | n_real | accuracy | macro_f1 | gunshot_recall | chainsaw_recall | gun_true_alerts | gun_false_alerts | saw_true_alerts | saw_false_alerts | test_folds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 42 | 623 | 64.37% | 57.90% | 91.00% | 21.05% | 3 | 16 | 1 | 0 | {"ESC-50": [1], "UrbanSound8K": [1, 2], "FSC22": [1, 2]} |
| 2 | 43 | 644 | 63.82% | 58.04% | 66.35% | 26.32% | 1 | 3 | 0 | 0 | {"ESC-50": [2], "UrbanSound8K": [3, 4], "FSC22": [3, 4]} |
| 3 | 44 | 668 | 63.92% | 56.41% | 85.34% | 15.79% | 3 | 1 | 1 | 0 | {"ESC-50": [3], "UrbanSound8K": [5, 6], "FSC22": [1, 5]} |
| 4 | 45 | 615 | 69.59% | 63.58% | 78.38% | 26.32% | 1 | 2 | 5 | 1 | {"ESC-50": [4], "UrbanSound8K": [7, 8], "FSC22": [2, 3]} |
| 5 | 46 | 604 | 60.60% | 50.57% | 80.65% | 7.89% | 1 | 6 | 0 | 0 | {"ESC-50": [5], "UrbanSound8K": [9, 10], "FSC22": [4, 5]} |

## Synthetic (separate, not headline)

- accuracy: 96.83% ± 2.66% (n=5)
- macro_f1: 96.36% ± 3.35% (n=5)
- pooled_n: 1200

| class | precision | recall | f1 | support_total |
| --- | --- | --- | --- | --- |
| gunshot | 100.00% ± 0.00% (n=5) | 97.93% ± 0.94% (n=5) | 98.95% ± 0.48% (n=5) | 485 |
| chainsaw | 93.36% ± 5.60% (n=5) | 96.56% ± 2.61% (n=5) | 94.89% ± 3.95% (n=5) | 297 |
| vehicle | 95.96% ± 2.74% (n=5) | 93.62% ± 9.17% (n=5) | 94.64% ± 6.16% (n=5) | 278 |
| ambient | 94.91% ± 6.35% (n=5) | 99.39% ± 1.21% (n=5) | 96.97% ± 3.29% (n=5) | 140 |
