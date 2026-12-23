# Threshold selection (real validation clips only)

Generated: 2026-12-23 18:22:54

Rule (fixed in advance): for each run, choose gunshot/chainsaw threshold on that run's REAL validation clips only as the highest recall with at most 5% false alerts on non-threat real validation clips. Tie-break: lower false-alert rate, higher precision, lower threshold. Applied once to test clips. If no threshold satisfies the 5% constraint, choose minimum false-alert rate then highest recall then higher precision then lower threshold (marked constraint_ok=NO).

# EXP-2 Arm A

Generated: 2026-12-23 18:22:54

Rule (fixed in advance): for each run, choose gunshot/chainsaw threshold on that run's REAL validation clips only as the highest recall with at most 5% false alerts on non-threat real validation clips. Tie-break: lower false-alert rate, higher precision, lower threshold. Applied once to test clips. Node never alerts for vehicle/ambient.

## Gunshot

| run | cur_thr | cur_TA | cur_FA | cur_prec | cur_recall | val_thr | val_FA_rate(non-threat) | val_recall | constraint_ok | test_TA | test_FA | test_prec | test_recall | support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.780 | 2.70% | 6.67% | yes | 1 | 1 | 50.00% | 6.67% | 15 |
| 2 | 0.90 | 0 | 1 | 0.00% | 0.00% | 0.613 | 4.50% | 26.67% | yes | 3 | 4 | 42.86% | 20.00% | 15 |
| 3 | 0.90 | 1 | 0 | 100.00% | 6.67% | 0.491 | 4.50% | 40.00% | yes | 10 | 8 | 55.56% | 66.67% | 15 |
| 4 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.800 | 4.50% | 13.33% | yes | 2 | 0 | 100.00% | 13.33% | 15 |
| 5 | 0.90 | 0 | 2 | 0.00% | 0.00% | 0.430 | 4.50% | 66.67% | yes | 10 | 10 | 50.00% | 66.67% | 15 |

Pooled (sum over runs): current TA/FA/alerts/support = 1/3/4/75, precision=25.00%; chosen-on-val TA/FA/alerts/support = 26/23/49/75, precision=53.06%

## Chainsaw

| run | cur_thr | cur_TA | cur_FA | cur_prec | cur_recall | val_thr | val_FA_rate(non-threat) | val_recall | constraint_ok | test_TA | test_FA | test_prec | test_recall | support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.80 | 3 | 2 | 60.00% | 13.04% | 0.565 | 4.85% | 69.57% | yes | 10 | 6 | 62.50% | 43.48% | 23 |
| 2 | 0.80 | 6 | 1 | 85.71% | 26.09% | 0.380 | 4.85% | 60.87% | yes | 16 | 11 | 59.26% | 69.57% | 23 |
| 3 | 0.80 | 1 | 1 | 50.00% | 4.35% | 0.000 | 4.85% | 43.48% | yes | 8 | 7 | 53.33% | 34.78% | 23 |
| 4 | 0.80 | 2 | 1 | 66.67% | 8.70% | 0.562 | 4.85% | 43.48% | yes | 8 | 4 | 66.67% | 34.78% | 23 |
| 5 | 0.80 | 5 | 4 | 55.56% | 21.74% | 0.694 | 4.85% | 30.43% | yes | 6 | 4 | 60.00% | 26.09% | 23 |

Pooled (sum over runs): current TA/FA/alerts/support = 17/9/26/115, precision=65.38%; chosen-on-val TA/FA/alerts/support = 48/32/80/115, precision=60.00%


# EXP-4 Arm A

Generated: 2026-12-23 18:22:54

Rule (fixed in advance): for each run, choose gunshot/chainsaw threshold on that run's REAL validation clips only as the highest recall with at most 5% false alerts on non-threat real validation clips. Tie-break: lower false-alert rate, higher precision, lower threshold. Applied once to test clips. Node never alerts for vehicle/ambient.

## Gunshot

| run | cur_thr | cur_TA | cur_FA | cur_prec | cur_recall | val_thr | val_FA_rate(non-threat) | val_recall | constraint_ok | test_TA | test_FA | test_prec | test_recall | support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.488 | 4.96% | 57.14% | yes | 14 | 8 | 63.64% | 66.67% | 21 |
| 2 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.419 | 4.26% | 52.38% | yes | 13 | 6 | 68.42% | 61.90% | 21 |
| 3 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.476 | 4.26% | 33.33% | yes | 12 | 8 | 60.00% | 57.14% | 21 |
| 4 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.639 | 4.96% | 19.05% | yes | 3 | 2 | 60.00% | 14.29% | 21 |
| 5 | 0.90 | 0 | 4 | 0.00% | 0.00% | 0.551 | 2.84% | 47.62% | yes | 10 | 10 | 50.00% | 47.62% | 21 |
| 6 | 0.90 | 0 | 1 | 0.00% | 0.00% | 0.576 | 4.96% | 52.38% | yes | 7 | 5 | 58.33% | 33.33% | 21 |
| 7 | 0.90 | 0 | 2 | 0.00% | 0.00% | 0.584 | 4.96% | 52.38% | yes | 8 | 10 | 44.44% | 38.10% | 21 |
| 8 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.608 | 4.26% | 38.10% | yes | 11 | 7 | 61.11% | 52.38% | 21 |
| 9 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.698 | 4.26% | 28.57% | yes | 6 | 5 | 54.55% | 28.57% | 21 |
| 10 | 0.90 | 0 | 2 | 0.00% | 0.00% | 0.505 | 4.26% | 61.90% | yes | 12 | 9 | 57.14% | 57.14% | 21 |

Pooled (sum over runs): current TA/FA/alerts/support = 0/9/9/210, precision=0.00%; chosen-on-val TA/FA/alerts/support = 96/70/166/210, precision=57.83%

## Chainsaw

| run | cur_thr | cur_TA | cur_FA | cur_prec | cur_recall | val_thr | val_FA_rate(non-threat) | val_recall | constraint_ok | test_TA | test_FA | test_prec | test_recall | support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.80 | 1 | 0 | 100.00% | 4.35% | 0.000 | 0.72% | 43.48% | yes | 9 | 6 | 60.00% | 39.13% | 23 |
| 2 | 0.80 | 1 | 0 | 100.00% | 4.35% | 0.351 | 3.60% | 26.09% | yes | 10 | 2 | 83.33% | 43.48% | 23 |
| 3 | 0.80 | 1 | 1 | 50.00% | 4.35% | 0.000 | 2.16% | 26.09% | yes | 8 | 4 | 66.67% | 34.78% | 23 |
| 4 | 0.80 | 0 | 0 | 0.00% | 0.00% | 0.000 | 3.60% | 34.78% | yes | 7 | 5 | 58.33% | 30.43% | 23 |
| 5 | 0.80 | 4 | 1 | 80.00% | 17.39% | 0.560 | 1.44% | 26.09% | yes | 7 | 4 | 63.64% | 30.43% | 23 |
| 6 | 0.80 | 0 | 0 | 0.00% | 0.00% | 0.398 | 1.44% | 47.83% | yes | 9 | 7 | 56.25% | 39.13% | 23 |
| 7 | 0.80 | 1 | 1 | 50.00% | 4.35% | 0.000 | 2.88% | 56.52% | yes | 15 | 7 | 68.18% | 65.22% | 23 |
| 8 | 0.80 | 0 | 0 | 0.00% | 0.00% | 0.000 | 1.44% | 30.43% | yes | 5 | 4 | 55.56% | 21.74% | 23 |
| 9 | 0.80 | 1 | 0 | 100.00% | 4.35% | 0.000 | 3.60% | 39.13% | yes | 6 | 6 | 50.00% | 26.09% | 23 |
| 10 | 0.80 | 2 | 0 | 100.00% | 8.70% | 0.448 | 2.88% | 30.43% | yes | 6 | 5 | 54.55% | 26.09% | 23 |

Pooled (sum over runs): current TA/FA/alerts/support = 11/3/14/230, precision=78.57%; chosen-on-val TA/FA/alerts/support = 82/50/132/230, precision=62.12%


# EXP-5 Arm A

Generated: 2026-12-23 18:22:54

Rule (fixed in advance): for each run, choose gunshot/chainsaw threshold on that run's REAL validation clips only as the highest recall with at most 5% false alerts on non-threat real validation clips. Tie-break: lower false-alert rate, higher precision, lower threshold. Applied once to test clips. Node never alerts for vehicle/ambient.

## Gunshot

| run | cur_thr | cur_TA | cur_FA | cur_prec | cur_recall | val_thr | val_FA_rate(non-threat) | val_recall | constraint_ok | test_TA | test_FA | test_prec | test_recall | support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.90 | 3 | 16 | 15.79% | 3.00% | 0.637 | 4.47% | 62.75% | yes | 77 | 34 | 69.37% | 77.00% | 100 |
| 2 | 0.90 | 1 | 3 | 25.00% | 0.96% | 0.499 | 4.58% | 90.91% | yes | 62 | 29 | 68.13% | 59.62% | 104 |
| 3 | 0.90 | 3 | 1 | 75.00% | 2.59% | 0.486 | 4.68% | 54.55% | yes | 92 | 30 | 75.41% | 79.31% | 116 |
| 4 | 0.90 | 1 | 2 | 33.33% | 0.90% | 0.716 | 4.95% | 56.52% | yes | 43 | 10 | 81.13% | 38.74% | 111 |
| 5 | 0.90 | 1 | 6 | 14.29% | 1.08% | 0.655 | 4.56% | 74.00% | yes | 48 | 25 | 65.75% | 51.61% | 93 |

Pooled (sum over runs): current TA/FA/alerts/support = 9/28/37/524, precision=24.32%; chosen-on-val TA/FA/alerts/support = 322/128/450/524, precision=71.56%

## Chainsaw

| run | cur_thr | cur_TA | cur_FA | cur_prec | cur_recall | val_thr | val_FA_rate(non-threat) | val_recall | constraint_ok | test_TA | test_FA | test_prec | test_recall | support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.80 | 1 | 0 | 100.00% | 2.63% | 0.370 | 0.00% | 39.13% | yes | 8 | 5 | 61.54% | 21.05% | 38 |
| 2 | 0.80 | 0 | 0 | 0.00% | 0.00% | 0.559 | 0.79% | 17.39% | yes | 7 | 0 | 100.00% | 18.42% | 38 |
| 3 | 0.80 | 1 | 0 | 100.00% | 2.63% | 0.000 | 0.58% | 26.09% | yes | 6 | 4 | 60.00% | 15.79% | 38 |
| 4 | 0.80 | 5 | 1 | 83.33% | 13.16% | 0.000 | 0.00% | 4.35% | yes | 10 | 4 | 71.43% | 26.32% | 38 |
| 5 | 0.80 | 0 | 0 | 0.00% | 0.00% | 0.517 | 0.00% | 4.35% | yes | 1 | 1 | 50.00% | 2.63% | 38 |

Pooled (sum over runs): current TA/FA/alerts/support = 7/1/8/190, precision=87.50%; chosen-on-val TA/FA/alerts/support = 32/14/46/190, precision=69.57%


# EXP-2 Arm B

Generated: 2026-12-23 18:22:54

Rule (fixed in advance): for each run, choose gunshot/chainsaw threshold on that run's REAL validation clips only as the highest recall with at most 5% false alerts on non-threat real validation clips. Tie-break: lower false-alert rate, higher precision, lower threshold. Applied once to test clips. Node never alerts for vehicle/ambient.

## Gunshot

| run | cur_thr | cur_TA | cur_FA | cur_prec | cur_recall | val_thr | val_FA_rate(non-threat) | val_recall | constraint_ok | test_TA | test_FA | test_prec | test_recall | support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.90 | 0 | 1 | 0.00% | 0.00% | 0.476 | 4.50% | 33.33% | yes | 7 | 6 | 53.85% | 46.67% | 15 |
| 2 | 0.90 | 1 | 1 | 50.00% | 6.67% | 0.385 | 3.60% | 80.00% | yes | 8 | 8 | 50.00% | 53.33% | 15 |
| 3 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.378 | 2.70% | 66.67% | yes | 12 | 5 | 70.59% | 80.00% | 15 |
| 4 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.610 | 2.70% | 33.33% | yes | 5 | 1 | 83.33% | 33.33% | 15 |
| 5 | 0.90 | 0 | 1 | 0.00% | 0.00% | 0.379 | 4.50% | 66.67% | yes | 11 | 7 | 61.11% | 73.33% | 15 |

Pooled (sum over runs): current TA/FA/alerts/support = 1/3/4/75, precision=25.00%; chosen-on-val TA/FA/alerts/support = 43/27/70/75, precision=61.43%

## Chainsaw

| run | cur_thr | cur_TA | cur_FA | cur_prec | cur_recall | val_thr | val_FA_rate(non-threat) | val_recall | constraint_ok | test_TA | test_FA | test_prec | test_recall | support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.80 | 2 | 1 | 66.67% | 8.70% | 0.533 | 4.85% | 65.22% | yes | 12 | 7 | 63.16% | 52.17% | 23 |
| 2 | 0.80 | 2 | 1 | 66.67% | 8.70% | 0.000 | 3.88% | 56.52% | yes | 14 | 9 | 60.87% | 60.87% | 23 |
| 3 | 0.80 | 0 | 0 | 0.00% | 0.00% | 0.622 | 4.85% | 34.78% | yes | 7 | 1 | 87.50% | 30.43% | 23 |
| 4 | 0.80 | 2 | 3 | 40.00% | 8.70% | 0.573 | 4.85% | 43.48% | yes | 10 | 4 | 71.43% | 43.48% | 23 |
| 5 | 0.80 | 0 | 1 | 0.00% | 0.00% | 0.460 | 4.85% | 56.52% | yes | 11 | 5 | 68.75% | 47.83% | 23 |

Pooled (sum over runs): current TA/FA/alerts/support = 6/6/12/115, precision=50.00%; chosen-on-val TA/FA/alerts/support = 54/26/80/115, precision=67.50%


# EXP-4 Arm B

Generated: 2026-12-23 18:22:54

Rule (fixed in advance): for each run, choose gunshot/chainsaw threshold on that run's REAL validation clips only as the highest recall with at most 5% false alerts on non-threat real validation clips. Tie-break: lower false-alert rate, higher precision, lower threshold. Applied once to test clips. Node never alerts for vehicle/ambient.

## Gunshot

| run | cur_thr | cur_TA | cur_FA | cur_prec | cur_recall | val_thr | val_FA_rate(non-threat) | val_recall | constraint_ok | test_TA | test_FA | test_prec | test_recall | support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.361 | 3.55% | 14.29% | yes | 7 | 4 | 63.64% | 33.33% | 21 |
| 2 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.328 | 1.42% | 66.67% | yes | 5 | 5 | 50.00% | 23.81% | 21 |
| 3 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.000 | 3.55% | 47.62% | yes | 15 | 5 | 75.00% | 71.43% | 21 |
| 4 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.510 | 4.96% | 19.05% | yes | 5 | 4 | 55.56% | 23.81% | 21 |
| 5 | 0.90 | 0 | 2 | 0.00% | 0.00% | 0.518 | 4.96% | 38.10% | yes | 8 | 6 | 57.14% | 38.10% | 21 |
| 6 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.000 | 3.55% | 61.90% | yes | 12 | 7 | 63.16% | 57.14% | 21 |
| 7 | 0.90 | 1 | 2 | 33.33% | 4.76% | 0.463 | 4.26% | 71.43% | yes | 11 | 7 | 61.11% | 52.38% | 21 |
| 8 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.518 | 2.84% | 52.38% | yes | 10 | 5 | 66.67% | 47.62% | 21 |
| 9 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.474 | 4.96% | 42.86% | yes | 11 | 7 | 61.11% | 52.38% | 21 |
| 10 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.499 | 4.26% | 52.38% | yes | 10 | 7 | 58.82% | 47.62% | 21 |

Pooled (sum over runs): current TA/FA/alerts/support = 1/4/5/210, precision=20.00%; chosen-on-val TA/FA/alerts/support = 94/57/151/210, precision=62.25%

## Chainsaw

| run | cur_thr | cur_TA | cur_FA | cur_prec | cur_recall | val_thr | val_FA_rate(non-threat) | val_recall | constraint_ok | test_TA | test_FA | test_prec | test_recall | support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.80 | 0 | 0 | 0.00% | 0.00% | 0.404 | 4.32% | 56.52% | yes | 10 | 9 | 52.63% | 43.48% | 23 |
| 2 | 0.80 | 0 | 0 | 0.00% | 0.00% | 0.000 | 3.60% | 34.78% | yes | 14 | 4 | 77.78% | 60.87% | 23 |
| 3 | 0.80 | 0 | 0 | 0.00% | 0.00% | 0.563 | 2.88% | 30.43% | yes | 7 | 2 | 77.78% | 30.43% | 23 |
| 4 | 0.80 | 1 | 1 | 50.00% | 4.35% | 0.478 | 2.16% | 13.04% | yes | 3 | 7 | 30.00% | 13.04% | 23 |
| 5 | 0.80 | 0 | 1 | 0.00% | 0.00% | 0.402 | 2.16% | 39.13% | yes | 10 | 5 | 66.67% | 43.48% | 23 |
| 6 | 0.80 | 0 | 0 | 0.00% | 0.00% | 0.460 | 4.32% | 56.52% | yes | 12 | 14 | 46.15% | 52.17% | 23 |
| 7 | 0.80 | 2 | 0 | 100.00% | 8.70% | 0.000 | 3.60% | 47.83% | yes | 12 | 9 | 57.14% | 52.17% | 23 |
| 8 | 0.80 | 1 | 0 | 100.00% | 4.35% | 0.355 | 4.32% | 47.83% | yes | 12 | 7 | 63.16% | 52.17% | 23 |
| 9 | 0.80 | 0 | 1 | 0.00% | 0.00% | 0.447 | 2.88% | 43.48% | yes | 11 | 5 | 68.75% | 47.83% | 23 |
| 10 | 0.80 | 0 | 1 | 0.00% | 0.00% | 0.388 | 4.32% | 43.48% | yes | 10 | 5 | 66.67% | 43.48% | 23 |

Pooled (sum over runs): current TA/FA/alerts/support = 4/4/8/230, precision=50.00%; chosen-on-val TA/FA/alerts/support = 101/67/168/230, precision=60.12%


# EXP-5 Arm B

Generated: 2026-12-23 18:22:54

Rule (fixed in advance): for each run, choose gunshot/chainsaw threshold on that run's REAL validation clips only as the highest recall with at most 5% false alerts on non-threat real validation clips. Tie-break: lower false-alert rate, higher precision, lower threshold. Applied once to test clips. Node never alerts for vehicle/ambient.

## Gunshot

| run | cur_thr | cur_TA | cur_FA | cur_prec | cur_recall | val_thr | val_FA_rate(non-threat) | val_recall | constraint_ok | test_TA | test_FA | test_prec | test_recall | support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.90 | 0 | 9 | 0.00% | 0.00% | 0.000 | 3.53% | 80.39% | yes | 58 | 31 | 65.17% | 58.00% | 100 |
| 2 | 0.90 | 1 | 0 | 100.00% | 0.96% | 0.000 | 4.84% | 67.27% | yes | 75 | 20 | 78.95% | 72.12% | 104 |
| 3 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.639 | 4.68% | 40.91% | yes | 74 | 17 | 81.32% | 63.79% | 116 |
| 4 | 0.90 | 0 | 0 | 0.00% | 0.00% | 0.541 | 4.62% | 52.17% | yes | 52 | 18 | 74.29% | 46.85% | 111 |
| 5 | 0.90 | 2 | 1 | 66.67% | 2.15% | 0.000 | 3.26% | 64.00% | yes | 57 | 22 | 72.15% | 61.29% | 93 |

Pooled (sum over runs): current TA/FA/alerts/support = 3/10/13/524, precision=23.08%; chosen-on-val TA/FA/alerts/support = 316/108/424/524, precision=74.53%

## Chainsaw

| run | cur_thr | cur_TA | cur_FA | cur_prec | cur_recall | val_thr | val_FA_rate(non-threat) | val_recall | constraint_ok | test_TA | test_FA | test_prec | test_recall | support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.80 | 0 | 0 | 0.00% | 0.00% | 0.000 | 0.59% | 26.09% | yes | 5 | 6 | 45.45% | 13.16% | 38 |
| 2 | 0.80 | 1 | 1 | 50.00% | 2.63% | 0.450 | 0.26% | 17.39% | yes | 7 | 4 | 63.64% | 18.42% | 38 |
| 3 | 0.80 | 1 | 0 | 100.00% | 2.63% | 0.438 | 0.88% | 39.13% | yes | 11 | 2 | 84.62% | 28.95% | 38 |
| 4 | 0.80 | 1 | 0 | 100.00% | 2.63% | 0.000 | 0.31% | 8.70% | yes | 3 | 0 | 100.00% | 7.89% | 38 |
| 5 | 0.80 | 0 | 1 | 0.00% | 0.00% | 0.414 | 0.90% | 8.70% | yes | 10 | 5 | 66.67% | 26.32% | 38 |

Pooled (sum over runs): current TA/FA/alerts/support = 3/2/5/190, precision=60.00%; chosen-on-val TA/FA/alerts/support = 36/17/53/190, precision=67.92%

