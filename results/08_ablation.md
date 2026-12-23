# 08 Ablations (baseline: EXP-4 Arm A)

Generated: 2026-12-22 17:16:05

| variant | accuracy | macro_f1 | gunshot_recall | gunshot_alerts | gunshot_false_alerts |
| --- | --- | --- | --- | --- | --- |
| Baseline EXP4 Arm A | 74.29% ± 2.46% (n=10) | 74.38% ± 2.48% (n=10) | 88.63% ± 4.68% (n=10) | 400 | 9 |
| V1_no_synth | 57.72% ± 4.89% (n=10) | 53.77% ± 7.13% (n=10) | 62.86% ± 13.24% (n=10) | 2 | 0 |
| V2_synth_only | 16.23% ± 1.79% (n=10) | 11.41% ± 2.67% (n=10) | 99.52% ± 1.51% (n=10) | 777 | 576 |
| V3_no_aug | 73.16% ± 2.77% (n=10) | 73.24% ± 2.67% (n=10) | 86.50% ± 4.95% (n=10) | 392 | 3 |
| V4_no_bandpass | 74.33% ± 2.23% (n=10) | 74.25% ± 2.34% (n=10) | 90.35% ± 3.38% (n=10) | 405 | 8 |
| V5 forced density (EXP4 Arm B) | 68.05% ± 2.93% (n=10) | 68.02% ± 3.18% (n=10) | 85.16% ± 5.63% (n=10) | 282 | 4 |



## Deviation vs baseline (EXP4 Arm A)

| variant | d_acc | d_macro_f1 | d_gunshot_recall | exceeds baseline std? |
|---|---:|---:|---:|---|
| V1_no_synth | -16.57pp | -20.61pp | -25.77pp | YES |
| V2_synth_only | -58.06pp | -62.97pp | +10.90pp | YES |
| V3_no_aug | -1.13pp | -1.14pp | -2.13pp | no |
| V4_no_bandpass | +0.04pp | -0.13pp | +1.72pp | no |
| V5 forced density | -6.24pp | -6.36pp | -3.47pp | YES |

Variants exceeding baseline std should be confirmed on EXP-5 (not auto-run here; see PROGRESS).
## EXP-5 confirmation of EXP-4 ablations (variants exceeding baseline std)

| variant | EXP-4 accuracy | EXP-5 confirmation accuracy | EXP-5 macro_f1 | EXP-5 gunshot_recall |
|---|---:|---:|---:|---:|
| V5_forced_density | see above | 72.15% ± 2.40% (n=5) | 71.66% ± 2.54% (n=5) | 82.47% ± 5.23% (n=5) |
| V1_no_synth | see above | 63.68% ± 5.59% (n=5) | 59.11% ± 7.84% (n=5) | 74.71% ± 7.94% (n=5) |
| V1_no_synth vs EXP-5 Arm A | — | -9.70pp | -15.04pp | -14.06pp |
| V2_synth_only | see above | 17.92% ± 1.53% (n=5) | 10.91% ± 1.68% (n=5) | 99.78% ± 0.48% (n=5) |
| V2_synth_only vs EXP-5 Arm A | — | -55.46pp | -63.24pp | +11.01pp |

V5 forced density on EXP-5 reuses EXP-5 Arm B (no retraining).

