# How many labelled selections are worth collecting?

In this [same-session follow-up](../../research/experiment-protocols/04-personalization.md), the primary comparison recovered 27 additional cued positions across eight people. Each person contributed the same final 20 selections to every row below. A correct position is a match to the target row and column.

| Training | Labelled setup | Stimulus time alone | Correct at 5 repetitions | Correct at 10 repetitions | Improved / tied / worse at 10 vs population |
| --- | ---: | ---: | ---: | ---: | ---: |
| Population | 0 | 0 | 94/160 | 125/160 | reference |
| Personal | 5 | 2½ min | 102/160 | 128/160 | 5 / 1 / 2 |
| Equal blend | 5 | 2½ min | 116/160 | 147/160 | 6 / 1 / 1 |
| Personal | 10 | 5 min | 124/160 | 145/160 | 5 / 0 / 3 |
| Equal blend | 10 | 5 min | 128/160 | 151/160 | 6 / 2 / 0 |
| Personal | 15 | 7½ min | 120/160 | 153/160 | 7 / 1 / 0 |
| Equal blend | 15 | 7½ min | 132/160 | 152/160 | 7 / 1 / 0 |

**Primary result.** At ten repetitions, the 15-selection blend improved from 78.125% to 95.0% versus population alone. The individual changes ranged from zero to six additional correct out of 20. The personal-only model recovered one more position overall than the blend. No evidence here establishes that either is superior across sites.

**Setup matters.** The ten-selection blend recovered 151 positions. Five more setup selections gained one more aggregate match for an extra 150 seconds of stimuli. Conversely the five-selection personal-only model lost up to 13 matches for one person. A short setup can harm performance. Keep a population fallback available and evaluate any switch on separate validation evidence.

**Time matters.** Compare the five-repetition blend after 15 setup selections with ten repetitions using population alone. With 30 vs 15 seconds per position, 450 seconds of setup takes 30 subsequent positions to recover in stimulus intervals. This excludes breaks, feedback, response windows, error repair and time spent fitting. The actual test block had only 20 positions. A communication speed advantage has not been demonstrated.

**Limits.** These eight people are also in EXP-03. The 160 positions are a subset of the previous 280. Never pool denominators across these studies. Calibration precedes evaluation on the same day. There is no unseen-site or next-day test. There are eight paired participants, not 160 independent participants. No sentences were authored, no language model was used, and nothing was spoken.

Run `uv run neurobridge personalize --output personal.csv` with the native BNCI cache and a fresh path. Compare the [full table](../results/exp04_personalization.csv). The reported setup times are reconstructed from marker spacing. The [original research](https://doi.org/10.3389/fnhum.2013.00732) describes the copy-spelling task.
