# EXP-2 Arm A

Generated: 2026-12-23 18:22:54

Headline = **real clips only**. Synthetic shown separately.


## Real-only (headline)

- accuracy: 58.73% ± 2.84% (n=5)
- macro_f1: 59.30% ± 2.96% (n=5)
- pooled_n: 630

### Per-class (real-only, mean ± std over runs)

| class | precision | recall | f1 | support_total |
| --- | --- | --- | --- | --- |
| gunshot | 56.08% ± 5.34% (n=5) | 70.67% ± 9.98% (n=5) | 61.88% ± 3.50% (n=5) | 75 |
| chainsaw | 59.81% ± 6.58% (n=5) | 60.87% ± 13.47% (n=5) | 59.66% ± 9.37% (n=5) | 115 |
| vehicle | 61.55% ± 5.58% (n=5) | 64.50% ± 6.00% (n=5) | 62.79% ± 4.63% (n=5) | 200 |
| ambient | 57.47% ± 2.85% (n=5) | 49.17% ± 3.86% (n=5) | 52.86% ± 2.14% (n=5) | 240 |

### Alerts (real-only, gunshot/chainsaw only; node never alerts for vehicle/ambient)

| class | alert_recall(mean±std) | precision(mean±std) | true_alerts_total | false_alerts_total | alerts_total | support_total |
| --- | --- | --- | --- | --- | --- | --- |
| gunshot | 1.33% ± 2.67% (n=5) | 20.00% ± 40.00% (n=5) | 1 | 3 | 4 | 75 |
| chainsaw | 14.78% ± 8.06% (n=5) | 63.59% ± 12.34% (n=5) | 17 | 9 | 26 | 115 |

### Pooled confusion matrix (real-only, sum over runs)

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 53 | 2 | 6 | 14 |
| chainsaw | 2 | 70 | 11 | 32 |
| vehicle | 13 | 16 | 129 | 42 |
| ambient | 28 | 29 | 65 | 118 |

### Per-run (real-only)

| run | seed | n_real | accuracy | macro_f1 | gunshot_recall | chainsaw_recall | gun_true_alerts | gun_false_alerts | saw_true_alerts | saw_false_alerts | test_folds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 42 | 126 | 59.52% | 60.02% | 60.00% | 65.22% | 0 | 0 | 3 | 2 | {"ESC-50": [1], "FSC22": [1]} |
| 2 | 43 | 126 | 63.49% | 63.95% | 73.33% | 73.91% | 0 | 1 | 6 | 1 | {"ESC-50": [2], "FSC22": [2]} |
| 3 | 44 | 126 | 54.76% | 54.69% | 86.67% | 34.78% | 1 | 0 | 1 | 1 | {"ESC-50": [3], "FSC22": [3]} |
| 4 | 45 | 126 | 57.94% | 59.21% | 60.00% | 65.22% | 0 | 0 | 2 | 1 | {"ESC-50": [4], "FSC22": [4]} |
| 5 | 46 | 126 | 57.94% | 58.60% | 73.33% | 65.22% | 0 | 2 | 5 | 4 | {"ESC-50": [5], "FSC22": [5]} |

## Synthetic (separate, not headline)

- accuracy: 98.50% ± 0.62% (n=5)
- macro_f1: 98.26% ± 1.16% (n=5)
- pooled_n: 600

| class | precision | recall | f1 | support_total |
| --- | --- | --- | --- | --- |
| gunshot | 100.00% ± 0.00% (n=5) | 96.82% ± 2.03% (n=5) | 98.37% ± 1.05% (n=5) | 258 |
| chainsaw | 97.49% ± 3.21% (n=5) | 99.35% ± 1.29% (n=5) | 98.37% ± 1.53% (n=5) | 157 |
| vehicle | 99.05% ± 1.90% (n=5) | 100.00% ± 0.00% (n=5) | 99.51% ± 0.98% (n=5) | 118 |
| ambient | 94.21% ± 8.94% (n=5) | 100.00% ± 0.00% (n=5) | 96.79% ± 5.05% (n=5) | 67 |
