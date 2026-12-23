# EXP-2 Arm B

Generated: 2026-12-23 18:22:54

Headline = **real clips only**. Arm B trained with forced 25% density; reported both with and without forced density on test clips.

## Arm B — WITH forced density on test clips (real-only headline)

- accuracy: 60.63% ± 4.39% (n=5)
- macro_f1: 60.95% ± 3.81% (n=5)
- pooled_n: 630

### Per-class

| class | precision | recall | f1 | support_total |
| --- | --- | --- | --- | --- |
| gunshot | 60.59% ± 5.62% (n=5) | 66.67% ± 9.43% (n=5) | 63.10% ± 5.89% (n=5) | 75 |
| chainsaw | 60.25% ± 7.12% (n=5) | 60.00% ± 4.26% (n=5) | 59.85% ± 3.97% (n=5) | 115 |
| vehicle | 63.28% ± 7.08% (n=5) | 65.00% ± 12.94% (n=5) | 63.06% ± 7.48% (n=5) | 200 |
| ambient | 61.14% ± 9.05% (n=5) | 55.42% ± 3.39% (n=5) | 57.81% ± 4.72% (n=5) | 240 |

### Alerts (gunshot/chainsaw only; node never alerts for vehicle/ambient)

| class | alert_recall(mean±std) | precision(mean±std) | true_alerts_total | false_alerts_total | alerts_total | support_total |
| --- | --- | --- | --- | --- | --- | --- |
| gunshot | 1.33% ± 2.67% (n=5) | 10.00% ± 20.00% (n=5) | 1 | 3 | 4 | 75 |
| chainsaw | 5.22% ± 4.26% (n=5) | 34.67% ± 29.93% (n=5) | 6 | 6 | 12 | 115 |

### Pooled confusion matrix

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 50 | 0 | 7 | 18 |
| chainsaw | 3 | 69 | 13 | 30 |
| vehicle | 15 | 14 | 130 | 41 |
| ambient | 15 | 33 | 59 | 133 |

### Per-run

| run | seed | n_real | accuracy | macro_f1 | gunshot_recall | chainsaw_recall | gun_true_alerts | gun_false_alerts | saw_true_alerts | saw_false_alerts | test_folds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 42 | 126 | 55.56% | 56.60% | 66.67% | 65.22% | 0 | 1 | 2 | 1 | {"ESC-50": [1], "FSC22": [1]} |
| 2 | 43 | 126 | 66.67% | 64.44% | 60.00% | 60.87% | 1 | 1 | 2 | 1 | {"ESC-50": [2], "FSC22": [2]} |
| 3 | 44 | 126 | 65.08% | 66.47% | 80.00% | 60.87% | 0 | 0 | 0 | 0 | {"ESC-50": [3], "FSC22": [3]} |
| 4 | 45 | 126 | 57.94% | 58.28% | 53.33% | 60.87% | 0 | 0 | 2 | 3 | {"ESC-50": [4], "FSC22": [4]} |
| 5 | 46 | 126 | 57.94% | 58.99% | 73.33% | 52.17% | 0 | 1 | 0 | 1 | {"ESC-50": [5], "FSC22": [5]} |

### Synthetic (separate, not headline)

- accuracy: 90.50% ± 5.07% (n=5)
- macro_f1: 87.82% ± 5.07% (n=5)
- pooled_n: 600

## Arm B — WITHOUT forced density on test clips (same saved model) (real-only headline)

- accuracy: 50.32% ± 7.57% (n=5)
- macro_f1: 41.78% ± 7.60% (n=5)
- pooled_n: 630

### Per-class

| class | precision | recall | f1 | support_total |
| --- | --- | --- | --- | --- |
| gunshot | 12.38% ± 15.24% (n=5) | 4.00% ± 5.33% (n=5) | 5.86% ± 7.52% (n=5) | 75 |
| chainsaw | 43.22% ± 11.74% (n=5) | 79.13% ± 14.39% (n=5) | 55.20% ± 11.59% (n=5) | 115 |
| vehicle | 63.74% ± 9.11% (n=5) | 66.00% ± 14.20% (n=5) | 63.57% ± 8.81% (n=5) | 200 |
| ambient | 49.52% ± 7.05% (n=5) | 37.92% ± 12.32% (n=5) | 42.50% ± 10.59% (n=5) | 240 |

### Alerts (gunshot/chainsaw only; node never alerts for vehicle/ambient)

| class | alert_recall(mean±std) | precision(mean±std) | true_alerts_total | false_alerts_total | alerts_total | support_total |
| --- | --- | --- | --- | --- | --- | --- |
| gunshot | 1.33% ± 2.67% (n=5) | 20.00% ± 40.00% (n=5) | 1 | 0 | 1 | 75 |
| chainsaw | 43.48% ± 18.85% (n=5) | 49.13% ± 8.50% (n=5) | 50 | 49 | 99 | 115 |

### Pooled confusion matrix

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 3 | 28 | 7 | 37 |
| chainsaw | 0 | 91 | 12 | 12 |
| vehicle | 3 | 26 | 132 | 39 |
| ambient | 13 | 75 | 61 | 91 |

### Per-run

| run | seed | n_real | accuracy | macro_f1 | gunshot_recall | chainsaw_recall | gun_true_alerts | gun_false_alerts | saw_true_alerts | saw_false_alerts | test_folds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 42 | 126 | 49.21% | 39.68% | 0.00% | 95.65% | 0 | 0 | 13 | 15 | {"ESC-50": [1], "FSC22": [1]} |
| 2 | 43 | 126 | 63.49% | 53.88% | 6.67% | 82.61% | 1 | 0 | 14 | 10 | {"ESC-50": [2], "FSC22": [2]} |
| 3 | 44 | 126 | 52.38% | 46.77% | 13.33% | 82.61% | 0 | 0 | 12 | 8 | {"ESC-50": [3], "FSC22": [3]} |
| 4 | 45 | 126 | 45.24% | 35.02% | 0.00% | 82.61% | 0 | 0 | 9 | 13 | {"ESC-50": [4], "FSC22": [4]} |
| 5 | 46 | 126 | 41.27% | 33.54% | 0.00% | 52.17% | 0 | 0 | 2 | 3 | {"ESC-50": [5], "FSC22": [5]} |

### Synthetic (separate, not headline)
