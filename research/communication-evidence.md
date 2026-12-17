# Communication people can control

**Research review and engineering decisions · 17 December 2026**

The strongest direction for NeuroBridge is a practical question. **How much personal setup is worth doing before someone can reliably finish their own message?** A good answer must include errors, refusal to answer, retries, setup and the option to use another input method. The [personalization study](../experiments/reports/personalization.md) starts to answer the setup question. The [manual board](../communicator/README.md) makes the alternative input path available now.

## Scope and evidence quality

This targeted review covers user preferences, communication assessment, P300 copy spelling, calibration, accessibility and comparable tools. Searches used combinations of ALS, BCI user priorities, AAC authorship, P300 dynamic stopping, selective classification, calibration and scanning. We prioritized original studies, data records, accessibility standards and the projects' own documentation. This is a narrative review. There was no exhaustive screening, pooled effect estimate or comparative trial of products.

| Evidence | What it changes here | Remaining uncertainty |
| --- | --- | --- |
| [Huggins and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC3286341/) surveyed 61 people with ALS at one clinic. Accuracy, speed and avoiding accidental activation mattered. A 90% command accuracy target satisfied 84% of respondents. | Record wrong selections and test idle operation separately. A selection should be reversible. | Historical preferences from one population cannot set a universal threshold. Our cued trials provide no idle-time denominator. |
| [ASHA's AAC practice portal](https://www.asha.org/practice-portal/professional-issues/augmentative-and-alternative-communication/) discusses direct and indirect selection, changing access needs, multilingual vocabularies and retaining personal voice. | Offer typing, phrases, scanning and user-controlled playback. Preserve a person's words when they change language. | Urdu phrasing needs review with native speakers who use AAC. Literacy, visual access and motor control vary. Symbol-based communication is still missing. |
| [Riccio and colleagues](https://doi.org/10.3389/fnhum.2013.00732) describe seven five-character copy tasks and ten repetitions per selection. | Use native trial boundaries, retain within-sequence order and measure positions against recorded cues. | The task supplies the intention. A spontaneous user can pause, change their mind or decline a message. |
| [Mainsah and colleagues](https://doi.org/10.1088/1741-2560/12/1/016013) evaluated dynamic stopping online with people with ALS. | Compare adaptive decisions with a fixed budget and report time costs. | An online benefit under their protocol does not establish a benefit for our different signals, thresholds or decoder. |
| [Thompson and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC3662584/) distinguish interface throughput from communication after enhancements. | Report exact messages, digit errors, repair and language overrides alongside decoder scores. | Simulated error correction and estimated WPM cannot measure the burden of actual edits. |
| [Guo and colleagues](https://proceedings.mlr.press/v70/guo17a) study post-hoc confidence calibration. [Geifman and El-Yaniv](https://arxiv.org/abs/1705.08500) examine classification with rejection. | Fit calibration on source data and report coverage alongside risk. | Results from other domains supply methods. Repeated EEG observations, drift and early stopping make guarantees inappropriate here. |
| [WCAG 2.2](https://www.w3.org/TR/WCAG22/) addresses keyboard operation, focus, timing, contrast and moving or flashing content. | Avoid visual flashing on the board, make scanning optional, provide a stop mechanism, visible focus and adjustable pace. | Browser checks do not establish conformance, screen-reader compatibility or physical switch usability. |

## Where existing tools are strong

| Comparator | Established capability | Fair comparison for NeuroBridge |
| --- | --- | --- |
| [BCI2000 P3Speller](https://bci2000.org/mediawiki/index.php/User_Tutorial%3APerforming_a_P300_Spelling_Session) | Online acquisition and spelling sessions with participant-specific configuration | Match montage, response window, stimulus timing, calibration time and opportunities for correction. Our dashboard uses synthetic scores. |
| [MOABB](https://moabb.neurotechx.com/) | Cross-subject and cross-session evaluation of EEG pipelines across datasets | Reproduce a public flash-classification benchmark before comparing downstream decisions. Never compare flash AUC directly with position accuracy. |
| [Cboard](https://www.cboard.io/en/) | Symbol communication, speech and offline capabilities | Compare ordinary message tasks, vocabulary setup and recovery when speech or network access fails. Include a symbol-based alternative for participants who prefer it. |
| [Intel ACAT](https://github.com/intel/acat/releases) | Configurable scanning, multiple input methods and language prediction | Compare using each person's preferred access method. Record time to undo, switch presses per message and control over suggested text. |

There is no common leaderboard spanning these tasks. A defensible contribution would be a reproducible comparison that follows a decision from ordered stimuli to verified communication and also reports when a simpler access method works better.

## What the project data change

1. **Personal setup deserves priority over adding a larger text model.** In [EXP-04](../experiments/reports/personalization.md) a blend trained with ten personal selections reached 151/160 at ten repetitions. Fifteen setup selections gave 152/160. Personal-only at fifteen reached 153/160. These differences are too small to select a universal winner. Test whether five fewer calibration selections save enough time across sessions.
2. **Confidence should trigger review.** In [EXP-03](../experiments/reports/ordered-replay.md) the temperature rule crossed 0.85 on 227 attempts and was wrong 47 times. Refusing the other 53 also removed 30 correct decisions. Display the opportunity cost beside the error rate. No output should be interpreted as consent.
3. **Vocabulary coverage comes before text prediction.** The historical 36-cell alphabet lacks zero. Dropping it changed numeric strings before scoring. The simulator now rejects unsupported characters. The separate board can type zero and Urdu. No claim of Urdu EEG decoding follows.
4. **Separate the models.** The dashboard combines a small local character n-gram with simulated evidence. EXP-03 and EXP-04 use no text prior. A language model cannot take credit for their accuracy. Suite A includes phrases similar to the n-gram corpus and is unsuitable for measuring novel-text generalization.

## Independent replication plan

[PhysioNet bigP3BCI v1.0.0](https://physionet.org/content/bigp3bci/1.0.0/) includes single- and multi-session tasks across study designs and populations. It is a candidate for independent evaluation. It was **not** used in the reported experiments.

- Freeze preprocessing, population model, calibration budgets, scoring and exclusions before opening outcomes. Publish the participant split manifest using dataset identifiers allowed by the license. Detect repeated people across files and studies.
- Build a dataset-specific event adapter. Audit physical units, sampling rate, montage, stimulus group membership and task phase. Validate known targets independently. Never assume the BNCI row-first mapping or 6×6 grid applies across studies. Report incompatible sessions and reasons.
- Hold out whole people for population transfer. For personalization train on earlier labelled sessions only, then lock parameters before the next session. Compare zero, five, ten and fifteen setup selections on identical future attempts. Separate copy spelling from free use and feedback from calibration.
- Primary endpoint is within-person change in correct positions per attempt on the next day at matched repetition budgets. Report per-person changes, uncertainty by participant resampling, wrong outputs, coverage and the lower tail by site. Never replace missing follow-up with successful trials.
- Treat language assistance as a separate paired experiment on a frozen, independently authored corpus. Include names, negation, code switching, repeated digits and out-of-alphabet requests. Record unsupported requests as coverage failures. Keep the same flash samples at each character across policies. Separate harms, rescues, uncertain outcomes and accepted edits.
- A failed replication, a large decline for even one person or unacceptable setup burden warrants investigating failure modes before deployment. An independent team should rerun the scripts on the locked cohort before any comparative performance claim.

## Participation and adoption

Invite AAC users and communication partners to determine how to signal stop, what counts as an unwanted output and how long setup is acceptable. Provide accessible consent, a non-BCI fallback and compensation. Obtain appropriate local ethics review before involving people. Start with a non-flashing board usability study. Keep ordinary access available throughout. See the [evaluation worksheet](../docs/communication-study.md).

The near-term success criterion is whether someone can finish, correct, decline or erase their chosen message with less effort. Clinical efficacy, emergency use and a global performance ranking remain unestablished.
