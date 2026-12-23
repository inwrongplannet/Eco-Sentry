# Alerts (real clips only, gunshot/chainsaw only)

Generated: 2026-12-23 18:22:54

Node never alerts for vehicle or ambient. Counts are real test clips only, pooled over runs; precision/recall also shown as mean±std over runs.
Current thresholds: gunshot=0.90, chainsaw=0.80 (vehicle/ambient not alerted).

| exp | variant | class | true_alerts | false_alerts | alerts_total | pooled_precision | alert_recall(mean±std) | precision(mean±std) | support_total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-2 Arm A | real-only | gunshot | 1 | 3 | 4 | 25.00% | 1.33% ± 2.67% (n=5) | 20.00% ± 40.00% (n=5) | 75 |
| EXP-2 Arm A | real-only | chainsaw | 17 | 9 | 26 | 65.38% | 14.78% ± 8.06% (n=5) | 63.59% ± 12.34% (n=5) | 115 |
| EXP-2 Arm B | no forced density on test | gunshot | 1 | 0 | 1 | 100.00% | 1.33% ± 2.67% (n=5) | 20.00% ± 40.00% (n=5) | 75 |
| EXP-2 Arm B | no forced density on test | chainsaw | 50 | 49 | 99 | 50.51% | 43.48% ± 18.85% (n=5) | 49.13% ± 8.50% (n=5) | 115 |
| EXP-2 Arm B | forced density on test | gunshot | 1 | 3 | 4 | 25.00% | 1.33% ± 2.67% (n=5) | 10.00% ± 20.00% (n=5) | 75 |
| EXP-2 Arm B | forced density on test | chainsaw | 6 | 6 | 12 | 50.00% | 5.22% ± 4.26% (n=5) | 34.67% ± 29.93% (n=5) | 115 |
| EXP-4 Arm A | real-only | gunshot | 0 | 9 | 9 | 0.00% | 0.00% ± 0.00% (n=10) | 0.00% ± 0.00% (n=10) | 210 |
| EXP-4 Arm A | real-only | chainsaw | 11 | 3 | 14 | 78.57% | 4.78% ± 4.94% (n=10) | 58.00% ± 42.14% (n=10) | 230 |
| EXP-4 Arm B | no forced density on test | gunshot | 2 | 4 | 6 | 33.33% | 0.95% ± 1.90% (n=10) | 13.33% ± 30.55% (n=10) | 210 |
| EXP-4 Arm B | no forced density on test | chainsaw | 38 | 32 | 70 | 54.29% | 16.52% ± 9.28% (n=10) | 50.45% ± 19.70% (n=10) | 230 |
| EXP-4 Arm B | forced density on test | gunshot | 1 | 4 | 5 | 20.00% | 0.48% ± 1.43% (n=10) | 3.33% ± 10.00% (n=10) | 210 |
| EXP-4 Arm B | forced density on test | chainsaw | 4 | 4 | 8 | 50.00% | 1.74% ± 2.88% (n=10) | 25.00% ± 40.31% (n=10) | 230 |
| EXP-5 Arm A (NON-STANDARD 2-fold test slices) | real-only | gunshot | 9 | 28 | 37 | 24.32% | 1.70% ± 0.90% (n=5) | 32.68% ± 22.24% (n=5) | 524 |
| EXP-5 Arm A (NON-STANDARD 2-fold test slices) | real-only | chainsaw | 7 | 1 | 8 | 87.50% | 3.68% ± 4.88% (n=5) | 56.67% ± 46.67% (n=5) | 190 |
| EXP-5 Arm B (NON-STANDARD 2-fold test slices) | no forced density on test | gunshot | 1 | 57 | 58 | 1.72% | 0.22% ± 0.43% (n=5) | 6.67% ± 13.33% (n=5) | 524 |
| EXP-5 Arm B (NON-STANDARD 2-fold test slices) | no forced density on test | chainsaw | 29 | 28 | 57 | 50.88% | 15.26% ± 22.78% (n=5) | 64.03% ± 36.89% (n=5) | 190 |
| EXP-5 Arm B (NON-STANDARD 2-fold test slices) | forced density on test | gunshot | 3 | 10 | 13 | 23.08% | 0.62% ± 0.85% (n=5) | 33.33% ± 42.16% (n=5) | 524 |
| EXP-5 Arm B (NON-STANDARD 2-fold test slices) | forced density on test | chainsaw | 3 | 2 | 5 | 60.00% | 1.58% ± 1.29% (n=5) | 50.00% ± 44.72% (n=5) | 190 |
