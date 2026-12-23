# EXP-5 Arm B (NON-STANDARD 2-fold test slices)

Generated: 2026-12-23 18:22:54

Headline = **real clips only**. Arm B trained with forced 25% density; reported both with and without forced density on test clips.

## Arm B — WITH forced density on test clips (real-only headline)

- accuracy: 66.47% ± 2.14% (n=5)
- macro_f1: 58.34% ± 2.24% (n=5)
- pooled_n: 3154

### Per-class

| class | precision | recall | f1 | support_total |
| --- | --- | --- | --- | --- |
| gunshot | 70.31% ± 5.39% (n=5) | 68.71% ± 8.71% (n=5) | 69.11% ± 4.86% (n=5) | 524 |
| chainsaw | 67.92% ± 19.30% (n=5) | 20.00% ± 8.09% (n=5) | 29.41% ± 10.26% (n=5) | 190 |
| vehicle | 69.42% ± 2.43% (n=5) | 69.29% ± 4.43% (n=5) | 69.24% ± 2.42% (n=5) | 1400 |
| ambient | 61.75% ± 4.28% (n=5) | 70.00% ± 6.84% (n=5) | 65.59% ± 5.34% (n=5) | 1040 |

### Alerts (gunshot/chainsaw only; node never alerts for vehicle/ambient)

| class | alert_recall(mean±std) | precision(mean±std) | true_alerts_total | false_alerts_total | alerts_total | support_total |
| --- | --- | --- | --- | --- | --- | --- |
| gunshot | 0.62% ± 0.85% (n=5) | 33.33% ± 42.16% (n=5) | 3 | 10 | 13 | 524 |
| chainsaw | 1.58% ± 1.29% (n=5) | 50.00% ± 44.72% (n=5) | 3 | 2 | 5 | 190 |

### Pooled confusion matrix

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 363 | 0 | 125 | 36 |
| chainsaw | 1 | 38 | 35 | 116 |
| vehicle | 130 | 5 | 968 | 297 |
| ambient | 27 | 18 | 267 | 728 |

### Per-run

| run | seed | n_real | accuracy | macro_f1 | gunshot_recall | chainsaw_recall | gun_true_alerts | gun_false_alerts | saw_true_alerts | saw_false_alerts | test_folds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 42 | 624 | 67.15% | 55.73% | 58.00% | 13.16% | 0 | 9 | 0 | 0 | {"ESC-50": [1], "UrbanSound8K": [1, 2], "FSC22": [1, 2]} |
| 2 | 43 | 641 | 67.55% | 60.76% | 72.12% | 23.68% | 1 | 0 | 1 | 1 | {"ESC-50": [2], "UrbanSound8K": [3, 4], "FSC22": [3, 4]} |
| 3 | 44 | 670 | 65.82% | 61.27% | 82.76% | 28.95% | 0 | 0 | 1 | 0 | {"ESC-50": [3], "UrbanSound8K": [5, 6], "FSC22": [1, 5]} |
| 4 | 45 | 615 | 69.11% | 56.83% | 69.37% | 7.89% | 0 | 0 | 1 | 0 | {"ESC-50": [4], "UrbanSound8K": [7, 8], "FSC22": [2, 3]} |
| 5 | 46 | 604 | 62.75% | 57.08% | 61.29% | 26.32% | 2 | 1 | 0 | 1 | {"ESC-50": [5], "UrbanSound8K": [9, 10], "FSC22": [4, 5]} |

### Synthetic (separate, not headline)

- accuracy: 87.08% ± 2.83% (n=5)
- macro_f1: 83.95% ± 4.30% (n=5)
- pooled_n: 1200

## Arm B — WITHOUT forced density on test clips (same saved model) (real-only headline)

- accuracy: 49.88% ± 2.15% (n=5)
- macro_f1: 34.77% ± 2.14% (n=5)
- pooled_n: 3154

### Per-class

| class | precision | recall | f1 | support_total |
| --- | --- | --- | --- | --- |
| gunshot | 9.83% ± 17.66% (n=5) | 2.51% ± 3.75% (n=5) | 3.87% ± 6.17% (n=5) | 524 |
| chainsaw | 40.63% ± 21.71% (n=5) | 23.16% ± 23.85% (n=5) | 24.74% ± 17.96% (n=5) | 190 |
| vehicle | 63.76% ± 3.47% (n=5) | 72.24% ± 3.77% (n=5) | 67.56% ± 1.12% (n=5) | 1400 |
| ambient | 38.54% ± 5.73% (n=5) | 48.56% ± 8.36% (n=5) | 42.90% ± 6.65% (n=5) | 1040 |

### Alerts (gunshot/chainsaw only; node never alerts for vehicle/ambient)

| class | alert_recall(mean±std) | precision(mean±std) | true_alerts_total | false_alerts_total | alerts_total | support_total |
| --- | --- | --- | --- | --- | --- | --- |
| gunshot | 0.22% ± 0.43% (n=5) | 6.67% ± 13.33% (n=5) | 1 | 57 | 58 | 524 |
| chainsaw | 15.26% ± 22.78% (n=5) | 64.03% ± 36.89% (n=5) | 29 | 28 | 57 | 190 |

### Pooled confusion matrix

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 12 | 7 | 92 | 413 |
| chainsaw | 35 | 44 | 45 | 66 |
| vehicle | 51 | 14 | 1011 | 324 |
| ambient | 49 | 43 | 443 | 505 |

### Per-run

| run | seed | n_real | accuracy | macro_f1 | gunshot_recall | chainsaw_recall | gun_true_alerts | gun_false_alerts | saw_true_alerts | saw_false_alerts | test_folds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 42 | 623 | 51.04% | 35.71% | 0.00% | 21.05% | 0 | 17 | 3 | 0 | {"ESC-50": [1], "UrbanSound8K": [1, 2], "FSC22": [1, 2]} |
| 2 | 43 | 646 | 48.30% | 32.50% | 2.88% | 7.89% | 0 | 36 | 2 | 1 | {"ESC-50": [2], "UrbanSound8K": [3, 4], "FSC22": [3, 4]} |
| 3 | 44 | 666 | 49.10% | 38.49% | 0.00% | 68.42% | 0 | 0 | 23 | 20 | {"ESC-50": [3], "UrbanSound8K": [5, 6], "FSC22": [1, 5]} |
| 4 | 45 | 615 | 47.48% | 33.52% | 0.00% | 18.42% | 0 | 2 | 1 | 0 | {"ESC-50": [4], "UrbanSound8K": [7, 8], "FSC22": [2, 3]} |
| 5 | 46 | 604 | 53.48% | 33.62% | 9.68% | 0.00% | 1 | 2 | 0 | 7 | {"ESC-50": [5], "UrbanSound8K": [9, 10], "FSC22": [4, 5]} |

### Synthetic (separate, not headline)

- accuracy: 33.75% ± 1.95% (n=5)
- macro_f1: 25.27% ± 3.27% (n=5)
- pooled_n: 1200
