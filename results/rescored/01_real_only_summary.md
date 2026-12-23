# Real-only rescored summary

Generated: 2026-12-23 18:22:54

Headline metrics are **real clips only**. Synthetic results are shown separately in per-exp files. No retraining performed; rescored from saved per-clip predictions (and saved models only for missing Arm B no-norm inference).

## Headline (real-only, pooled over runs; mean±std over runs)

| exp | accuracy | macro_f1 | gunshot recall | chainsaw recall | gunshot true/false alerts | chainsaw true/false alerts | pooled real n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-2 Arm A | 58.73% ± 2.84% (n=5) | 59.30% ± 2.96% (n=5) | 70.67% ± 9.98% (n=5) | 60.87% ± 13.47% (n=5) | 1/3 | 17/9 | 630 |
| EXP-2 Arm B (no forced density on test) | 50.32% ± 7.57% (n=5) | 41.78% ± 7.60% (n=5) | 4.00% ± 5.33% (n=5) | 79.13% ± 14.39% (n=5) | 1/0 | 50/49 | 630 |
| EXP-2 Arm B (forced density on test) | 60.63% ± 4.39% (n=5) | 60.95% ± 3.81% (n=5) | 66.67% ± 9.43% (n=5) | 60.00% ± 4.26% (n=5) | 1/3 | 6/6 | 630 |
| EXP-4 Arm A | 57.78% ± 3.94% (n=10) | 56.21% ± 4.48% (n=10) | 73.33% ± 12.45% (n=10) | 38.70% ± 12.37% (n=10) | 0/9 | 11/3 | 1620 |
| EXP-4 Arm B (no forced density on test) | 45.06% ± 3.68% (n=10) | 37.99% ± 3.88% (n=10) | 10.95% ± 8.79% (n=10) | 53.91% ± 15.46% (n=10) | 2/4 | 38/32 | 1620 |
| EXP-4 Arm B (forced density on test) | 55.93% ± 3.55% (n=10) | 55.61% ± 2.58% (n=10) | 61.43% ± 18.50% (n=10) | 51.30% ± 10.07% (n=10) | 1/4 | 4/4 | 1620 |
| EXP-5 Arm A (NON-STANDARD 2-fold test slices) | 64.46% ± 2.90% (n=5) | 57.30% ± 4.16% (n=5) | 80.34% ± 8.23% (n=5) | 19.47% ± 6.98% (n=5) | 9/28 | 7/1 | 3154 |
| EXP-5 Arm B (NON-STANDARD 2-fold test slices) (no forced density on test) | 49.88% ± 2.15% (n=5) | 34.77% ± 2.14% (n=5) | 2.51% ± 3.75% (n=5) | 23.16% ± 23.85% (n=5) | 1/57 | 29/28 | 3154 |
| EXP-5 Arm B (NON-STANDARD 2-fold test slices) (forced density on test) | 66.47% ± 2.14% (n=5) | 58.34% ± 2.24% (n=5) | 68.71% ± 8.71% (n=5) | 20.00% ± 8.09% (n=5) | 3/10 | 3/2 | 3154 |

## Note on repeated test clips
- EXP-2: each real ESC-50/FSC22 clip appears in exactly 1 test fold (630 unique real clips, 630 test instances).
- EXP-4: US8K/FSC22 clips are tested once across 10 runs, but ESC-50 has only 5 official folds so ESC-50 clips are tested twice across 10 runs (990 unique real clips, 1620 test instances; 630 clips tested more than once). Pooled counts include these repeated evaluations.
- EXP-5 (non-standard 2-fold test slices): most clips tested once, but wrapped FSC-22 slices cause 150 FSC-22 clips to be tested twice (3004 unique real clips, 3154 test instances).
- Ablations/Arm B follow the same protocol as their base experiment.

## Pooled real-only confusion matrices

### EXP-2 Arm A

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 53 | 2 | 6 | 14 |
| chainsaw | 2 | 70 | 11 | 32 |
| vehicle | 13 | 16 | 129 | 42 |
| ambient | 28 | 29 | 65 | 118 |

### EXP-2 Arm B — without forced density on test

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 3 | 28 | 7 | 37 |
| chainsaw | 0 | 91 | 12 | 12 |
| vehicle | 3 | 26 | 132 | 39 |
| ambient | 13 | 75 | 61 | 91 |

### EXP-2 Arm B — with forced density on test

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 50 | 0 | 7 | 18 |
| chainsaw | 3 | 69 | 13 | 30 |
| vehicle | 15 | 14 | 130 | 41 |
| ambient | 15 | 33 | 59 | 133 |

### EXP-4 Arm A

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 154 | 0 | 35 | 21 |
| chainsaw | 9 | 89 | 37 | 95 |
| vehicle | 49 | 14 | 392 | 125 |
| ambient | 70 | 41 | 188 | 301 |

### EXP-4 Arm B — without forced density on test

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 23 | 48 | 74 | 65 |
| chainsaw | 2 | 124 | 22 | 82 |
| vehicle | 8 | 26 | 388 | 158 |
| ambient | 49 | 124 | 232 | 195 |

### EXP-4 Arm B — with forced density on test

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 129 | 0 | 49 | 32 |
| chainsaw | 6 | 118 | 33 | 73 |
| vehicle | 45 | 18 | 365 | 152 |
| ambient | 44 | 73 | 189 | 294 |

### EXP-5 Arm A (NON-STANDARD 2-fold test slices)

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 421 | 0 | 70 | 33 |
| chainsaw | 12 | 37 | 28 | 113 |
| vehicle | 141 | 4 | 965 | 290 |
| ambient | 56 | 13 | 361 | 610 |

### EXP-5 Arm B (NON-STANDARD 2-fold test slices) — without forced density on test

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 12 | 7 | 92 | 413 |
| chainsaw | 35 | 44 | 45 | 66 |
| vehicle | 51 | 14 | 1011 | 324 |
| ambient | 49 | 43 | 443 | 505 |

### EXP-5 Arm B (NON-STANDARD 2-fold test slices) — with forced density on test

| true\pred | gunshot | chainsaw | vehicle | ambient |
| --- | --- | --- | --- | --- |
| gunshot | 363 | 0 | 125 | 36 |
| chainsaw | 1 | 38 | 35 | 116 |
| vehicle | 130 | 5 | 968 | 297 |
| ambient | 27 | 18 | 267 | 728 |
