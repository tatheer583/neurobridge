# EXP-03 · Recorded-order P300 replay

**Question.** How often does a position decoded from actual flashes match the cued row and column? Can declining low-confidence selections reduce wrong outputs without losing most attempts?

Use the eight local BNCI 2014-008 recordings. For each test person hold the next person in cyclic file order for calibration. Fit the classifier only on the other six. Keep all 35 selections and all ten repetitions, in time order. Reject malformed recordings before fitting. Use no text prior or ground-truth feedback at inference.

Compare fixed budgets of one, three, five and ten sequences with the first crossing of 0.85 after at least two sequences. Evaluate both forced selection at ten and abstention at ten. These are exploratory settings chosen before computing new scores, with earlier repository reports available. Never tune them on test outcomes.

Report correct, wrong and declined counts, fraction answered, error among answered, mean sequences and correct per attempt. Include declines in time and attempt denominators. Report macro averages and participant variation. Calibration is assessed separately on held-out flashes. Compare against a fixed ten-sequence baseline within each person.

This estimates offline decisions under recorded stimuli. Later flashes can occur inside an earlier response window. Time saved is hypothetical. No participant used the stopping rule, confirmed the answers or composed free text. Position accuracy cannot establish message accuracy, user preference or suitability for care.
