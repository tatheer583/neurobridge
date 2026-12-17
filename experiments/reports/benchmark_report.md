# NeuroBridge Empirical Benchmark Report (EXP-01 & EXP-02)

> **Generated automatically by `models/training/run_benchmarks.py`**  
> **Total Runtime:** `4902.0 s` | **Total Subject Evaluations:** `163` (EXP-01) + `160` (EXP-02)

> **Historical run.** EXP-02 used the first five prompts from each v1 suite and silently removed unsupported symbols, including zero. It sampled flash logits with replacement. These figures cannot establish numeric accuracy, message authorship or live performance. The current runner uses all v2 prompts, matches draws by position and retains natural P300 validation prevalence. Treat new runs as a different protocol. See [recorded replay](ordered-replay.md) and [personalization](personalization.md) for separate analyses.

## 1. EXP-01 — Multi-Platform Cross-Subject Decoding & Calibration Summary

| Dataset | Paradigm | Model | Causal | Alignment | Subj | ROC-AUC | Bal. Acc | ECE Raw | ECE Cal | Infer (ms) |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bciciv_2a` | motor_imagery | `shallow` | True | `causal_oea` | 9 | **0.771** | 0.510 | 0.132 | **0.090** | 0.63 |
| `bciciv_2a` | motor_imagery | `eegnet` | True | `causal_oea` | 9 | **0.731** | 0.468 | 0.132 | **0.120** | 1.04 |
| `bciciv_2a` | motor_imagery | `riemannian_ts` | False | `batch_ea` | 9 | **0.607** | 0.340 | 0.179 | **0.074** | 0.66 |
| `bciciv_2a` | motor_imagery | `riemannian_ts` | True | `causal_oea` | 9 | **0.605** | 0.336 | 0.193 | **0.085** | 0.74 |
| `bciciv_2a` | motor_imagery | `riemannian_ts` | True | `none` | 9 | **0.584** | 0.289 | 0.148 | **0.075** | 1.29 |
| `physionet_mi` | motor_imagery | `riemannian_ts` | True | `causal_oea` | 6 | **0.685** | 0.357 | 0.459 | **0.153** | 2.66 |
| `als_p300` | p300 | `eegnet` | True | `causal_oea` | 8 | **0.781** | 0.710 | 0.047 | **0.030** | 0.17 |
| `als_p300` | p300 | `eegnet` | True | `none` | 8 | **0.776** | 0.702 | 0.111 | **0.047** | 0.14 |
| `als_p300` | p300 | `xdawn_rg` | True | `none` | 8 | **0.766** | 0.694 | 0.046 | **0.026** | 0.58 |
| `als_p300` | p300 | `xdawn_rg` | False | `batch_ea` | 8 | **0.764** | 0.696 | 0.043 | **0.025** | 0.83 |
| `als_p300` | p300 | `xdawn_rg` | True | `causal_oea` | 8 | **0.762** | 0.695 | 0.046 | **0.028** | 0.65 |
| `bnci2014_009_p300` | p300 | `xdawn_rg` | True | `causal_oea` | 5 | **0.857** | 0.774 | 0.049 | **0.034** | 0.63 |
| `healthy_to_als_8ch_transfer` | p300_clinical_transfer | `eegnet` | True | `causal_oea` | 8 | **0.677** | 0.609 | 0.049 | **0.053** | 0.11 |
| `healthy_to_als_8ch_transfer` | p300_clinical_transfer | `eegnet` | True | `none` | 8 | **0.669** | 0.611 | 0.056 | **0.124** | 0.16 |
| `healthy_to_als_8ch_transfer` | p300_clinical_transfer | `xdawn_rg` | True | `causal_oea` | 8 | **0.663** | 0.578 | 0.059 | **0.044** | 0.86 |
| `healthy_to_als_8ch_transfer` | p300_clinical_transfer | `xdawn_rg` | True | `none` | 8 | **0.658** | 0.559 | 0.031 | **0.032** | 0.66 |
| `kalunga2016_ssvep` | ssvep | `fbcca_1.50s` | True | `training_free` | 4 | **0.531** | 0.391 | 0.386 | **0.386** | 27.05 |
| `kalunga2016_ssvep` | ssvep | `fbcca_1.00s` | True | `training_free` | 4 | **0.479** | 0.339 | 0.443 | **0.443** | 24.93 |
| `nakanishi2015_ssvep` | ssvep | `fbcca_1.50s` | True | `training_free` | 9 | **0.918** | 0.648 | 0.176 | **0.176** | 106.50 |
| `nakanishi2015_ssvep` | ssvep | `fbcca_1.00s` | True | `training_free` | 9 | **0.799** | 0.391 | 0.174 | **0.174** | 97.03 |
| `nakanishi2015_ssvep` | ssvep | `fbcca_0.75s` | True | `training_free` | 9 | **0.711** | 0.248 | 0.234 | **0.234** | 95.00 |

## 2. EXP-02 — Closed-Loop Brain-to-LLM Speller & Agency Audit

| Dataset | Policy | Suite | Char Acc | CER | Overcorr | Mean Seq | Utility (bpm) | Wolpaw ITR | Net WPM |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `als_p300_eegnet_oea` | `naive_unbounded_lm` | `suite_a_aac` | 0.907 | 0.093 | 0.016 | 3.02 | **32.55** | 33.30 | 1.27 |
| `als_p300_eegnet_oea` | `neurobridge_cal_bounded_lm` | `suite_a_aac` | 0.740 | 0.260 | 0.001 | 3.76 | **16.12** | 19.72 | 0.63 |
| `als_p300_eegnet_oea` | `uncal_bds_eeg` | `suite_a_aac` | 0.712 | 0.288 | 0.000 | 4.80 | **11.38** | 14.87 | 0.44 |
| `als_p300_eegnet_oea` | `cal_bds_eeg` | `suite_a_aac` | 0.675 | 0.325 | 0.000 | 4.34 | **10.30** | 14.92 | 0.40 |
| `als_p300_eegnet_oea` | `fixed_5seq_eeg` | `suite_a_aac` | 0.696 | 0.304 | 0.000 | 5.00 | **10.05** | 13.66 | 0.39 |
| `als_p300_eegnet_oea` | `neurobridge_cal_bounded_lm` | `suite_b_oov` | 0.697 | 0.303 | 0.016 | 4.09 | **12.29** | 16.58 | 0.48 |
| `als_p300_eegnet_oea` | `fixed_5seq_eeg` | `suite_b_oov` | 0.738 | 0.262 | 0.000 | 5.00 | **12.23** | 15.11 | 0.48 |
| `als_p300_eegnet_oea` | `uncal_bds_eeg` | `suite_b_oov` | 0.722 | 0.278 | 0.000 | 4.77 | **11.92** | 15.19 | 0.46 |
| `als_p300_eegnet_oea` | `cal_bds_eeg` | `suite_b_oov` | 0.692 | 0.308 | 0.000 | 4.37 | **11.23** | 15.41 | 0.44 |
| `als_p300_eegnet_oea` | `naive_unbounded_lm` | `suite_b_oov` | 0.567 | 0.433 | 0.164 | 3.97 | **4.75** | 12.27 | 0.19 |
| `als_p300_xdawn_rg_oea` | `naive_unbounded_lm` | `suite_a_aac` | 0.810 | 0.189 | 0.014 | 2.71 | **27.56** | 30.27 | 1.07 |
| `als_p300_xdawn_rg_oea` | `neurobridge_cal_bounded_lm` | `suite_a_aac` | 0.726 | 0.274 | 0.002 | 4.18 | **13.90** | 17.45 | 0.54 |
| `als_p300_xdawn_rg_oea` | `uncal_bds_eeg` | `suite_a_aac` | 0.648 | 0.352 | 0.000 | 4.38 | **8.84** | 14.00 | 0.34 |
| `als_p300_xdawn_rg_oea` | `fixed_5seq_eeg` | `suite_a_aac` | 0.663 | 0.337 | 0.000 | 5.00 | **8.38** | 12.77 | 0.33 |
| `als_p300_xdawn_rg_oea` | `cal_bds_eeg` | `suite_a_aac` | 0.644 | 0.356 | 0.000 | 4.70 | **7.99** | 12.95 | 0.31 |
| `als_p300_xdawn_rg_oea` | `fixed_5seq_eeg` | `suite_b_oov` | 0.694 | 0.303 | 0.000 | 5.00 | **9.97** | 13.76 | 0.39 |
| `als_p300_xdawn_rg_oea` | `neurobridge_cal_bounded_lm` | `suite_b_oov` | 0.669 | 0.329 | 0.021 | 4.44 | **9.94** | 14.63 | 0.39 |
| `als_p300_xdawn_rg_oea` | `cal_bds_eeg` | `suite_b_oov` | 0.655 | 0.345 | 0.000 | 4.66 | **8.74** | 13.57 | 0.34 |
| `als_p300_xdawn_rg_oea` | `uncal_bds_eeg` | `suite_b_oov` | 0.639 | 0.361 | 0.000 | 4.37 | **8.47** | 13.87 | 0.33 |
| `als_p300_xdawn_rg_oea` | `naive_unbounded_lm` | `suite_b_oov` | 0.509 | 0.491 | 0.116 | 3.32 | **3.84** | 12.21 | 0.15 |

## 3. Subject-Level Hypothesis Statistical Checks (Wilcoxon Signed-Rank)

```json
{
  "H1_mi_causal_oea_vs_none_bal_acc": {
    "n_subjects": 9,
    "mean_a": 0.28877314814814814,
    "mean_b": 0.33641975308641975,
    "mean_delta": 0.04764660493827159,
    "ci95_low": 0.024305555555555542,
    "ci95_high": 0.0680941358024691,
    "p_value": 0.01171875,
    "rank_biserial_r": 0.9111111111111111
  },
  "H2_als_eegnet_ece_raw_vs_cal": {
    "n_subjects": 8,
    "mean_a": 0.04683483736814148,
    "mean_b": 0.02993946239057775,
    "mean_delta": -0.01689537497756373,
    "ci95_low": -0.02839665634646069,
    "ci95_high": -0.004862086425041346,
    "p_value": 0.078125,
    "rank_biserial_r": -0.7222222222222222
  },
  "H3_oov_cer_naive_vs_neurobridge": {
    "n_subjects": 8,
    "mean_a": 0.43287037037037035,
    "mean_b": 0.3032407407407407,
    "mean_delta": -0.12962962962962965,
    "ci95_low": -0.16435185185185186,
    "ci95_high": -0.09027777777777778,
    "p_value": 0.0078125,
    "rank_biserial_r": -1.0
  },
  "H3_oov_overcorrection_naive_vs_neurobridge": {
    "n_subjects": 8,
    "mean_a": 0.16435185185185183,
    "mean_b": 0.016203703703703703,
    "mean_delta": -0.14814814814814814,
    "ci95_low": -0.18055555555555552,
    "ci95_high": -0.11805555555555555,
    "p_value": 0.0078125,
    "rank_biserial_r": -1.0
  }
}
```

## 4. Generated Publication Figures

- `fig1_multiplatform_benchmark.png`: ![fig1_multiplatform_benchmark](figures/fig1_multiplatform_benchmark.png)
- `fig2_calibration_reliability.png`: ![fig2_calibration_reliability](figures/fig2_calibration_reliability.png)
- `fig3_bds_llm_agency_tradeoff.png`: ![fig3_bds_llm_agency_tradeoff](figures/fig3_bds_llm_agency_tradeoff.png)
