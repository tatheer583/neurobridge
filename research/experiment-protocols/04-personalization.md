# EXP-04 · Is setup time worth it?

EXP-03 exposed large between-person differences. A fixed population decoder could miss a person's response pattern. Test a fixed, low-cost personalization rule on the same cohort. This is a follow-up analysis, with no independent replication yet.

1. Fix the evaluation set to the final 20 selections per person, leaving the first 15 for possible calibration. Do not train on the gap when using fewer examples.
2. Build a population reference from all seven other people using the EXP-03 features and LDA. This reference differs from EXP-03 because there is no separate temperature fit.
3. Fit personal LDA models on the first 5, 10 and 15 labelled selections. Compare each alone and averaged with population log odds using equal weights. No test-set weight search.
4. Score every variant on exactly the same 160 positions at five and ten repetitions. Primary comparison is 15-selection blend versus population at ten repetitions. Report all settings, participants improving, tying and worsening, and paired differences. The eight people are the units of comparison.
5. At 12 stimuli × 10 repetitions × 250 ms, 15 calibration selections cost 450 seconds of stimulus intervals alone. Account for this burden separately. No same-session gain establishes day-to-day reliability.

Fixed-budget accuracy is the endpoint. Avoid confidence claims since a blend of log odds has no guaranteed calibration. Inspect per-person regressions even if average accuracy improves.
