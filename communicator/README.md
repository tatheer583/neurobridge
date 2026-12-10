# Communicator

Real-time P300 speller frontend + backend.

## Run

From the repository root (with the virtualenv activated):

```powershell
.venv\Scripts\Activate.ps1
uvicorn communicator.backend.app:app --reload --port 8000
```

Then open <http://127.0.0.1:8000>.

## What it does

- `GET /api/matrix` — the 6×6 speller matrix.
- `POST /api/decode` — decode a character from 12 row/column target scores.
- `POST /api/simulate` — demo mode: given a target character, generate a
  block-randomized row/column sequence and noisy scores, decode, and return the
  result. The frontend animates the sequence and shows the decoded character.

The decode path is the same logic used by the offline evaluation
(`paradigms/p300/speller.py`), so the UI exercises the real character decision.

## Connecting real EEG

Replace the `/api/simulate` call in `frontend/app.js` with a stream of online
single-trial target probabilities per stimulus code (from `models/xdawn_lda.py`),
then call `/api/decode` with the accumulated 12-code score vector. A streaming
endpoint can be added to `backend/app.py` when hardware integration lands.
