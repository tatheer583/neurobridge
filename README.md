# NeuroBridge

NeuroBridge is an open research project for accessible communication and EEG-based spelling. It includes a **local English and Urdu communication workspace**, a standalone offline board, a synthetic P300 simulator and reproducible experiments on recorded EEG.

**Research prototype.** The manual workspace, experimental eye keyboard and EEG simulator operate separately. No part of the workspace connects to a headset, alerts a caregiver or provides an emergency service.

## Try it

**Phase 4** · [Eye typing](docs/phase-4.md) adds opt-in blink scanning, gaze dwell and gaze with blink confirmation in English and Urdu. It edits a private draft in a separate tab. The camera starts only on request. See the [verified recording inventory](datasets/README.md#verified-local-collection) for the six EEG benchmark inputs.

Open [the offline board](communicator/frontend/board.html) from a local copy in a browser. No installation or internet connection is required for the board. Use phrases, typing or switch scanning. Show a message in large print or request a device-local voice. See the [access and privacy guide](communicator/README.md).

For the **communication workspace**, launch a local server from the repository root with Python 3.11 and uv.

```sh
uv run --no-project --with fastapi --with uvicorn python -m uvicorn communicator.assist.app:app --host 127.0.0.1 --port 8010 --no-proxy-headers --no-access-log
```

Open [Communicate](http://127.0.0.1:8010/communicate). The initial installation may need internet. A checkout with the full environment installed can use `uv run --no-sync neurobridge assist` directly. See [workspace instructions](communicator/README.md#communication-workspace) for grouped scanning, local voices and offline use.

For the **research dashboard**, run these commands separately.

```sh
uv sync --locked --extra dev
uv run neurobridge serve
```

Open [the dashboard](http://127.0.0.1:8000/) to compare results and try simulated predictions. The local character n-gram suggests symbols. You decide whether to keep them.

## What the recordings show

| Experiment | Result | Interpretation |
| --- | --- | --- |
| [EXP-03 · Ordered replay](experiments/reports/ordered-replay.md) | 220/280 correct with ten sequences. Temperature-based early stopping reached 210/280 using 6.79 sequences on average. | Earlier stopping reduced repetitions and increased errors. Declining uncertain trials also lost correct choices. |
| [EXP-04 · Personal calibration](experiments/reports/personalization.md) | At ten repetitions the population model recovered 125/160 positions. After 15 personal calibration selections the blend recovered 152/160 and personal LDA recovered 153/160. | Personal setup costs at least 7½ minutes of stimulus intervals. The benefit has only been tested within the same session. |

Both analyses use the same eight [BNCI 2014-008 recordings](https://doi.org/10.3389/fnhum.2013.00732). The second evaluation uses the final 20 selections per person. These are cued row-and-column matches. No participant used this software to communicate. There is no independent clinical evaluation.

Read the [research synthesis and comparison with existing systems](research/communication-evidence.md), [evaluation worksheet](docs/communication-study.md) and [safety notes](docs/safety.md).

## Reproduce the studies

The two analysis commands read the local cache and never initiate downloads. If the cache is empty, review the dataset terms and use the first command to obtain all eight files. Set `NEUROBRIDGE_DATA_DIR` to change the default `datasets/raw` location. Keep raw recordings and identifiers out of Git.

```sh
uv run neurobridge data download --dataset als_p300
uv run neurobridge replay --output replay.csv
uv run neurobridge personalize --output personal.csv
```

Use fresh output paths, or omit `--output` for terminal results only. Compare with [EXP-03 CSV](experiments/results/exp03_ordered.csv) and [EXP-04 CSV](experiments/results/exp04_personalization.csv). Protocols describe the [disjoint person splits](research/experiment-protocols/03-ordered-replay.md) and [chronological personal setup](research/experiment-protocols/04-personalization.md).

## Other research paths

- `uv run neurobridge data list` shows registered datasets. Availability, licensing and hardware requirements vary.
- `uv run python experiments/run_baseline.py --dataset synthetic --n-train 60 --n-test 30` runs the synthetic xDAWN + LDA baseline.
- `uv run neurobridge train --epochs 12` creates a new EXP-01/02 research run in `experiments/runs/`. MOABB may fetch datasets during training. Review the [historical run](experiments/reports/benchmark_report.md) and [Phase 2 changes and limitations](docs/phase-2.md) before comparing results.
- [Architecture](docs/architecture.md), [literature review](research/literature-review/README.md) and [roadmap](docs/roadmap.md) describe additional research directions.

## Check the code

```sh
uv run ruff check eeg paradigms models communicator tests
uv run pytest
uv build --wheel
uv run python -I tests/check_wheel.py dist
```

The [Chrome interaction checks](communicator/README.md#browser-integration-test) run separately from pytest.

Code is distributed under the [MIT license](LICENSE). Dataset terms apply separately.

For a reproducible EEG spelling example, [download and replay a complete checkerboard session](datasets/README.md#reproduce-a-checkerboard-spelling-session).
