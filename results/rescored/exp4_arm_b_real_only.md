# EXP-4 Arm B

Generated: 2026-12-23 18:22:54

Headline = **real clips only**. Arm B trained with forced 25% density; reported both with and without forced density on test clips.

## Arm B — WITH forced density on test clips (real-only headline)

- accuracy: 55.93% ± 3.55% (n=10)
- macro_f1: 55.61% ± 2.58% (n=10)
- pooled_n: 1620

### Per-class

| class | precision | recall | f1 | support_total |
| --- | --- | --- | --- | --- |
| gunshot | 58.51% ± 7.81% (n=10) | 61.43% ± 18.50% (n=10) | 58.19% ± 11.16% (n=10) | 210 |
| chainsaw | 57.85% ± 10.34% (n=10) | 51.30% ± 10.07% (n=10) | 53.69% ± 7.60% (n=10) | 230 |
| vehicle | 57.81% ± 6.59% (n=10) | 62.93% ± 11.26% (n=10) | 59.77% ± 6.84% (n=10) | 580 |
| ambient | 53.91% ± 6.96% (n=10) | 49.00% ± 9.40% (n=10) | 50.79% ± 6.54% (n=10) | 600 |

### Alerts (gunshot/chainsaw only; node never alerts for vehicle/ambient)

| class | alert_recall(mean±std) | precision(mean±std) | true_alerts_total | false_alerts_total | alerts_total | support_total |
| --- | --- | --- | --- | --- | --- | --- |
| gunshot | 0.48% ± 1.43% (n=10) | 3.33% ± 10.00% (n=10) | 1 | 4 | 5 | 210 |
| chainsaw | 1.74% ± 2.88% (n=10) | 25.00% ± 40.31% (n=10) | 4 | 4 | 8 | 230 |

### Pooled confusion matrix

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 129 | 0 | 49 | 32 |
| chainsaw | 6 | 118 | 33 | 73 |
| vehicle | 45 | 18 | 365 | 152 |
| ambient | 44 | 73 | 189 | 294 |

### Per-run

| run | seed | n_real | accuracy | macro_f1 | gunshot_recall | chainsaw_recall | gun_true_alerts | gun_false_alerts | saw_true_alerts | saw_false_alerts | test_folds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 42 | 162 | 53.70% | 51.49% | 33.33% | 52.17% | 0 | 0 | 0 | 0 | {"ESC-50": [1], "UrbanSound8K": [1], "FSC22": [1]} |
| 2 | 43 | 162 | 62.96% | 58.88% | 28.57% | 60.87% | 0 | 0 | 0 | 0 | {"ESC-50": [2], "UrbanSound8K": [2], "FSC22": [2]} |
| 3 | 44 | 162 | 55.56% | 56.60% | 71.43% | 47.83% | 0 | 0 | 0 | 0 | {"ESC-50": [3], "UrbanSound8K": [3], "FSC22": [3]} |
| 4 | 45 | 162 | 58.02% | 53.62% | 47.62% | 34.78% | 0 | 0 | 1 | 1 | {"ESC-50": [4], "UrbanSound8K": [4], "FSC22": [4]} |
| 5 | 46 | 162 | 51.23% | 53.19% | 80.95% | 43.48% | 0 | 2 | 0 | 1 | {"ESC-50": [5], "UrbanSound8K": [5], "FSC22": [5]} |
| 6 | 47 | 162 | 51.23% | 53.55% | 57.14% | 73.91% | 0 | 0 | 0 | 0 | {"ESC-50": [1], "UrbanSound8K": [6], "FSC22": [1]} |
| 7 | 48 | 162 | 60.49% | 59.35% | 71.43% | 52.17% | 1 | 2 | 2 | 0 | {"ESC-50": [2], "UrbanSound8K": [7], "FSC22": [2]} |
| 8 | 49 | 162 | 56.17% | 58.58% | 80.95% | 52.17% | 0 | 0 | 1 | 0 | {"ESC-50": [3], "UrbanSound8K": [8], "FSC22": [3]} |
| 9 | 50 | 162 | 54.94% | 54.81% | 61.90% | 52.17% | 0 | 0 | 0 | 1 | {"ESC-50": [4], "UrbanSound8K": [9], "FSC22": [4]} |
| 10 | 51 | 162 | 54.94% | 56.03% | 80.95% | 43.48% | 0 | 0 | 0 | 1 | {"ESC-50": [5], "UrbanSound8K": [10], "FSC22": [5]} |

### Synthetic (separate, not headline)

- accuracy: 84.42% ± 6.03% (n=10)
- macro_f1: 80.71% ± 8.14% (n=10)
- pooled_n: 1200

## Arm B — WITHOUT forced density on test clips (same saved model) (real-only headline)

- accuracy: 45.06% ± 3.68% (n=10)
- macro_f1: 37.99% ± 3.88% (n=10)
- pooled_n: 1620

### Per-class

| class | precision | recall | f1 | support_total |
| --- | --- | --- | --- | --- |
| gunshot | 24.29% ± 15.19% (n=10) | 10.95% ± 8.79% (n=10) | 14.50% ± 10.45% (n=10) | 210 |
| chainsaw | 43.24% ± 12.92% (n=10) | 53.91% ± 15.46% (n=10) | 44.82% ± 9.83% (n=10) | 230 |
| vehicle | 55.63% ± 8.45% (n=10) | 66.90% ± 12.04% (n=10) | 59.60% ± 5.97% (n=10) | 580 |
| ambient | 37.57% ± 6.09% (n=10) | 32.50% ± 18.09% (n=10) | 33.03% ± 12.44% (n=10) | 600 |

### Alerts (gunshot/chainsaw only; node never alerts for vehicle/ambient)

| class | alert_recall(mean±std) | precision(mean±std) | true_alerts_total | false_alerts_total | alerts_total | support_total |
| --- | --- | --- | --- | --- | --- | --- |
| gunshot | 0.95% ± 1.90% (n=10) | 13.33% ± 30.55% (n=10) | 2 | 4 | 6 | 210 |
| chainsaw | 16.52% ± 9.28% (n=10) | 50.45% ± 19.70% (n=10) | 38 | 32 | 70 | 230 |

### Pooled confusion matrix

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 23 | 48 | 74 | 65 |
| chainsaw | 2 | 124 | 22 | 82 |
| vehicle | 8 | 26 | 388 | 158 |
| ambient | 49 | 124 | 232 | 195 |

### Per-run

| run | seed | n_real | accuracy | macro_f1 | gunshot_recall | chainsaw_recall | gun_true_alerts | gun_false_alerts | saw_true_alerts | saw_false_alerts | test_folds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 42 | 162 | 47.53% | 39.42% | 9.52% | 43.48% | 0 | 0 | 0 | 0 | {"ESC-50": [1], "UrbanSound8K": [1], "FSC22": [1]} |
| 2 | 43 | 162 | 48.77% | 41.11% | 4.76% | 52.17% | 1 | 0 | 4 | 5 | {"ESC-50": [2], "UrbanSound8K": [2], "FSC22": [2]} |
| 3 | 44 | 162 | 46.30% | 39.48% | 4.76% | 56.52% | 0 | 0 | 6 | 3 | {"ESC-50": [3], "UrbanSound8K": [3], "FSC22": [3]} |
| 4 | 45 | 162 | 48.15% | 40.11% | 19.05% | 17.39% | 0 | 0 | 1 | 1 | {"ESC-50": [4], "UrbanSound8K": [4], "FSC22": [4]} |
| 5 | 46 | 162 | 43.83% | 33.31% | 0.00% | 47.83% | 0 | 0 | 6 | 3 | {"ESC-50": [5], "UrbanSound8K": [5], "FSC22": [5]} |
| 6 | 47 | 162 | 39.51% | 35.98% | 19.05% | 69.57% | 0 | 0 | 6 | 9 | {"ESC-50": [1], "UrbanSound8K": [6], "FSC22": [1]} |
| 7 | 48 | 162 | 49.38% | 42.99% | 14.29% | 69.57% | 1 | 2 | 6 | 5 | {"ESC-50": [2], "UrbanSound8K": [7], "FSC22": [2]} |
| 8 | 49 | 162 | 42.59% | 32.94% | 9.52% | 65.22% | 0 | 0 | 4 | 3 | {"ESC-50": [3], "UrbanSound8K": [8], "FSC22": [3]} |
| 9 | 50 | 162 | 46.30% | 42.50% | 28.57% | 69.57% | 0 | 2 | 3 | 1 | {"ESC-50": [4], "UrbanSound8K": [9], "FSC22": [4]} |
| 10 | 51 | 162 | 38.27% | 32.03% | 0.00% | 47.83% | 0 | 0 | 2 | 2 | {"ESC-50": [5], "UrbanSound8K": [10], "FSC22": [5]} |

### Synthetic (separate, not headline)

- accuracy: 54.75% ± 9.04% (n=10)
- macro_f1: 47.87% ± 9.06% (n=10)
- pooled_n: 1200
