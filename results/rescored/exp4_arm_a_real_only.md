# EXP-4 Arm A

Generated: 2026-12-23 18:22:54

Headline = **real clips only**. Synthetic shown separately.


## Real-only (headline)

- accuracy: 57.78% ± 3.94% (n=10)
- macro_f1: 56.21% ± 4.48% (n=10)
- pooled_n: 1620

### Per-class (real-only, mean ± std over runs)

| class | precision | recall | f1 | support_total |
| --- | --- | --- | --- | --- |
| gunshot | 54.72% ± 5.56% (n=10) | 73.33% ± 12.45% (n=10) | 62.25% ± 7.09% (n=10) | 210 |
| chainsaw | 61.52% ± 9.44% (n=10) | 38.70% ± 12.37% (n=10) | 46.75% ± 10.72% (n=10) | 230 |
| vehicle | 60.63% ± 5.17% (n=10) | 67.59% ± 8.58% (n=10) | 63.47% ± 4.74% (n=10) | 580 |
| ambient | 55.74% ± 4.77% (n=10) | 50.17% ± 8.86% (n=10) | 52.40% ± 5.63% (n=10) | 600 |

### Alerts (real-only, gunshot/chainsaw only; node never alerts for vehicle/ambient)

| class | alert_recall(mean±std) | precision(mean±std) | true_alerts_total | false_alerts_total | alerts_total | support_total |
| --- | --- | --- | --- | --- | --- | --- |
| gunshot | 0.00% ± 0.00% (n=10) | 0.00% ± 0.00% (n=10) | 0 | 9 | 9 | 210 |
| chainsaw | 4.78% ± 4.94% (n=10) | 58.00% ± 42.14% (n=10) | 11 | 3 | 14 | 230 |

### Pooled confusion matrix (real-only, sum over runs)

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 154 | 0 | 35 | 21 |
| chainsaw | 9 | 89 | 37 | 95 |
| vehicle | 49 | 14 | 392 | 125 |
| ambient | 70 | 41 | 188 | 301 |

### Per-run (real-only)

| run | seed | n_real | accuracy | macro_f1 | gunshot_recall | chainsaw_recall | gun_true_alerts | gun_false_alerts | saw_true_alerts | saw_false_alerts | test_folds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 42 | 162 | 58.02% | 57.18% | 80.95% | 39.13% | 0 | 0 | 1 | 0 | {"ESC-50": [1], "UrbanSound8K": [1], "FSC22": [1]} |
| 2 | 43 | 162 | 64.81% | 63.09% | 61.90% | 43.48% | 0 | 0 | 1 | 0 | {"ESC-50": [2], "UrbanSound8K": [2], "FSC22": [2]} |
| 3 | 44 | 162 | 58.64% | 57.24% | 76.19% | 34.78% | 0 | 0 | 1 | 1 | {"ESC-50": [3], "UrbanSound8K": [3], "FSC22": [3]} |
| 4 | 45 | 162 | 56.17% | 51.06% | 42.86% | 30.43% | 0 | 0 | 0 | 0 | {"ESC-50": [4], "UrbanSound8K": [4], "FSC22": [4]} |
| 5 | 46 | 162 | 58.02% | 58.93% | 80.95% | 52.17% | 0 | 4 | 4 | 1 | {"ESC-50": [5], "UrbanSound8K": [5], "FSC22": [5]} |
| 6 | 47 | 162 | 51.85% | 52.24% | 76.19% | 43.48% | 0 | 1 | 0 | 0 | {"ESC-50": [1], "UrbanSound8K": [6], "FSC22": [1]} |
| 7 | 48 | 162 | 62.96% | 63.19% | 80.95% | 65.22% | 0 | 2 | 1 | 1 | {"ESC-50": [2], "UrbanSound8K": [7], "FSC22": [2]} |
| 8 | 49 | 162 | 56.17% | 53.62% | 90.48% | 21.74% | 0 | 0 | 0 | 0 | {"ESC-50": [3], "UrbanSound8K": [8], "FSC22": [3]} |
| 9 | 50 | 162 | 51.85% | 49.39% | 71.43% | 26.09% | 0 | 0 | 1 | 0 | {"ESC-50": [4], "UrbanSound8K": [9], "FSC22": [4]} |
| 10 | 51 | 162 | 59.26% | 56.20% | 71.43% | 30.43% | 0 | 2 | 2 | 0 | {"ESC-50": [5], "UrbanSound8K": [10], "FSC22": [5]} |

## Synthetic (separate, not headline)

- accuracy: 96.58% ± 2.06% (n=10)
- macro_f1: 96.05% ± 2.42% (n=10)
- pooled_n: 1200

| class | precision | recall | f1 | support_total |
| --- | --- | --- | --- | --- |
| gunshot | 99.81% ± 0.56% (n=10) | 95.01% ± 5.05% (n=10) | 97.28% ± 2.77% (n=10) | 507 |
| chainsaw | 96.62% ± 3.67% (n=10) | 95.90% ± 3.72% (n=10) | 96.17% ± 2.41% (n=10) | 322 |
| vehicle | 95.43% ± 5.13% (n=10) | 99.55% ± 1.36% (n=10) | 97.36% ± 2.66% (n=10) | 232 |
| ambient | 89.66% ± 12.26% (n=10) | 98.40% ± 3.21% (n=10) | 93.40% ± 7.86% (n=10) | 139 |
