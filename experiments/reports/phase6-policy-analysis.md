# Phase 6 paired character error analysis

The archived EXP-02 simulation contains eight ALS participants evaluated with two decoders on familiar AAC phrases and an out-of-vocabulary suite. Each comparison pairs the bounded fusion policy with a baseline for the same participant, suite and decoder. A negative difference means fewer character errors with bounded fusion. The same participants contribute to both decoders.

| Decoder | Suite | Comparison policy | CER difference (pp) | 95% CI (pp) | Exact p | Holm p |
|---|---|---|---:|---:|---:|---:|
| als_p300_eegnet_oea | suite_a_aac | naive_unbounded_lm | +16.67 | +11.71 to +21.40 | 0.0078 | 0.0625 |
| als_p300_eegnet_oea | suite_a_aac | cal_bds_eeg | -6.53 | -10.02 to -3.04 | 0.0391 | 0.1172 |
| als_p300_eegnet_oea | suite_b_oov | naive_unbounded_lm | -12.96 | -16.44 to -9.03 | 0.0078 | 0.0625 |
| als_p300_eegnet_oea | suite_b_oov | cal_bds_eeg | -0.46 | -4.63 to +3.94 | 0.9219 | 1.0000 |
| als_p300_xdawn_rg_oea | suite_a_aac | naive_unbounded_lm | +8.45 | +5.97 to +11.04 | 0.0078 | 0.0625 |
| als_p300_xdawn_rg_oea | suite_a_aac | cal_bds_eeg | -8.22 | -10.25 to -6.42 | 0.0078 | 0.0625 |
| als_p300_xdawn_rg_oea | suite_b_oov | naive_unbounded_lm | -16.20 | -22.22 to -9.72 | 0.0156 | 0.0625 |
| als_p300_xdawn_rg_oea | suite_b_oov | cal_bds_eeg | -1.62 | -6.95 to +3.47 | 0.6875 | 1.0000 |

On unfamiliar text, both decoders show lower error with bounded fusion than with the unbounded language model. Against calibrated EEG alone, both estimates are close to zero and their intervals include differences in either direction. On familiar phrases the unbounded policy has the lowest error of the three. These results describe simulated spelling from archived scores. Live typing and participant preference require separate observations.

The table reports mean paired differences and pointwise percentile intervals from 2,000 participant bootstrap samples (seed 42). The two-sided signed-rank test enumerates all signs of nonzero paired differences, using average ranks for ties. Holm adjustment covers the eight exploratory comparisons in this report. With eight pairs the smallest attainable two-sided p is 0.0078125, above the first Holm cutoff of 0.00625 at familywise alpha 0.05.

Reproduce from the repository root with `python -m experiments.phase6_policy_analysis`. Input is `experiments/results/exp02_communicator_simulation.csv`.
