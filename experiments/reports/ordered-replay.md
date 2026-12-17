# How often did the replay choose the right cell?

In the [ordered replay](../../research/experiment-protocols/03-ordered-replay.md), the strongest fixed budget recovered **220 of 280 cued positions**. Results varied from 21 to 34 correct per person out of 35. These were eight existing BNCI recordings, one recording per person.

| Rule with temperature scaling | Correct | Wrong | Declined | Wrong among answered | Mean sequences |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 1 | 60 | 220 | 0 | 78.6% | 1.00 |
| Fixed 3 | 131 | 149 | 0 | 53.2% | 3.00 |
| Fixed 5 | 165 | 115 | 0 | 41.1% | 5.00 |
| Fixed 10 | 220 | 60 | 0 | 21.4% | 10.00 |
| Stop early, force at 10 | 210 | 70 | 0 | 25.0% | 6.79 |
| Stop early, decline at 10 | 180 | 47 | 53 | 20.7% | 6.79 |

With the same stopping times, withholding the last 53 uncertain selections prevented 23 wrong outputs and withheld 30 correct ones. An automatic retry would incur extra time. Compared with ten fixed sequences, forced early stopping reduced sequence count by 32.1% and lost ten correct answers. Each person contributed 35 attempts. Equal denominators make pooled and macro correct fractions identical here. Answered denominators differ.

## Why 0.85 is insufficient

The temperature rule answered 227 times and missed 47. The observed conditional error exceeded 15%. Raw scores missed 63 of 251. Affine calibration missed 49 of 213 and yielded only one correct selection out of 35 for the worst fold. Never use the score as a guarantee of intent. Flash NLL improved from 0.3981 to 0.3967 with temperature scaling, while Brier worsened slightly from 0.2404 to 0.2407. Small changes in flash loss need not improve downstream decisions.

Each cell receives exactly two contributions per complete repetition. Adding the same intercept to every flash adds the same constant to every cell and cancels in softmax. A positive global slope leaves fixed-budget rankings unchanged. It can still change when a threshold is crossed. Incomplete or unequally weighted flashes would invalidate that cancellation.

## Reproduce

Run `uv run neurobridge replay --output replay.csv` with a new output path after caching `als_p300`. Compare with the [18 aggregate rows](../results/exp03_ordered.csv). The command checks the native 256 Hz files, extracts 750 ms after each onset through a causal 0.5–20 Hz filter, averages 16 bins across eight channels and fits shrinkage LDA. Calibration uses all 4,200 validation flashes at their original prevalence. For each test person there are 25,200 training flashes. The multiclass Brier definition sums squared errors over both classes.

The 750 ms response window spans subsequent 250 ms stimulus intervals. Decisions require the last window to finish. An interrupted presentation could change the response. Replaying fewer sequences does not measure actual communication time. The folds share training data, and flashes from a person are dependent. Treat differences as exploratory. This study neither reconstructs a participant's message nor tests language assistance or clinical outcomes.
