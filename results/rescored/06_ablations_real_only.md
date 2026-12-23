# 08 Ablations rescored (real clips only)

Generated: 2026-12-23 18:22:54

Baseline and V1-V5 scored on real test clips only. Node never alerts for vehicle/ambient.

## Clip-set note (before rescoring)

- V1_no_synth (exp4_v1_no_synth): same real test clip set as baseline per run = True. 
- V2_synth_only (exp4_v2_synth_only): same real test clip set as baseline per run = True. 
- V3_no_aug (exp4_v3_no_aug): same real test clip set as baseline per run = True. 
- V4_no_bandpass (exp4_v4_no_bandpass): same real test clip set as baseline per run = True. 
- V5 forced density (EXP4 Arm B) (exp4_arm_b): same real test clip set as baseline per run = True. 

## Real-only metrics (headline)


| variant | accuracy | macro_f1 | gunshot_recall | chainsaw_recall | gun_true_alerts | gun_false_alerts | saw_true_alerts | saw_false_alerts | pooled_real_n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline EXP4 Arm A (real-only) | 57.78% ± 3.94% (n=10) | 56.21% ± 4.48% (n=10) | 73.33% ± 12.45% (n=10) | 38.70% ± 12.37% (n=10) | 0 | 9 | 11 | 3 | 1620 |
| V1_no_synth | 57.72% ± 4.64% (n=10) | 53.77% ± 6.77% (n=10) | 62.86% ± 12.56% (n=10) | 26.09% ± 15.80% (n=10) | 2 | 0 | 2 | 0 | 1620 |
| V2_synth_only | 16.23% ± 1.70% (n=10) | 11.41% ± 2.53% (n=10) | 99.52% ± 1.43% (n=10) | 15.65% ± 12.17% (n=10) | 201 | 576 | 5 | 70 | 1620 |
| V3_no_aug | 56.98% ± 4.00% (n=10) | 54.93% ± 4.27% (n=10) | 72.38% ± 12.01% (n=10) | 35.65% ± 9.08% (n=10) | 0 | 3 | 1 | 1 | 1620 |
| V4_no_bandpass | 57.84% ± 3.62% (n=10) | 55.38% ± 4.14% (n=10) | 73.33% ± 10.48% (n=10) | 32.61% ± 12.79% (n=10) | 2 | 8 | 9 | 7 | 1620 |
| V5 forced density (EXP4 Arm B) | 55.93% ± 3.55% (n=10) | 55.61% ± 2.58% (n=10) | 61.43% ± 18.50% (n=10) | 51.30% ± 10.07% (n=10) | 1 | 4 | 4 | 4 | 1620 |

## Deviation vs baseline (real-only)

| variant | d_acc(pp) | d_macro_f1(pp) | d_gunshot_recall(pp) | exceeds baseline std? |
| --- | --- | --- | --- | --- |
| V1_no_synth | -0.06 | -2.44 | -10.48 | no |
| V2_synth_only | -41.54 | -44.81 | +26.19 | YES |
| V3_no_aug | -0.80 | -1.28 | -0.95 | no |
| V4_no_bandpass | +0.06 | -0.83 | +0.00 | no |
| V5 forced density (EXP4 Arm B) | -1.85 | -0.61 | -11.90 | no |

Variants needing EXP-5 confirmation (not run): ['V2_synth_only']

V5 is EXP-4 Arm B (forced density) rescored on real clips; EXP-5 Arm B also reported separately.
