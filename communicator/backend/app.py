"""NeuroBridge communicator backend.

A small FastAPI service exposing the P300 speller matrix, row/column decoding,
and a simulator endpoint that drives the frontend without EEG hardware.

Run from the repository root::

    uvicorn communicator.backend.app:app --reload --port 8000
"""

from __future__ import annotations

import os

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, FiniteFloat

from communicator.backend.local import LocalResearchOnly
from paradigms.p300.sequence import make_sequence
from paradigms.p300.speller import (
    CHARS,
    MATRIX,
    char_to_codes,
    decode_from_code_scores,
)

FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")

app = FastAPI(title="NeuroBridge Communicator", version="0.1.0")
app.add_middleware(LocalResearchOnly)


class DecodeRequest(BaseModel):
    scores: list[FiniteFloat] = Field(..., description="12 target scores, code 1..12")


class SimulateRequest(BaseModel):
    target: str = Field(default="R", min_length=1, max_length=1, pattern=r"^[A-Za-z1-9_]$")
    n_reps: int = 5
    noise: FiniteFloat = Field(default=0.5, ge=0, le=100)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)


def _decode_detail(scores):
    scores = np.asarray(scores, dtype=float)
    col_code = 1 + int(np.argmax(scores[:6]))
    row_code = 7 + int(np.argmax(scores[6:]))
    tied = any(np.count_nonzero(group == group.max()) > 1 for group in (scores[:6], scores[6:]))
    legacy = decode_from_code_scores(scores)
    return {
        # Preserve the classic forced-choice result only for legacy consumers.
        "char": legacy,
        "decision": "abstain" if tied else "propose",
        "selected_symbol": None if tied else legacy,
        "reason": "tied_scores" if tied else None,
        "col_code": col_code,
        "row_code": row_code,
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "neurobridge-communicator", "simulation_only": True}


@app.get("/api/matrix")
def get_matrix():
    return {
        "rows": ["".join(row) for row in MATRIX],
        "chars": CHARS,
    }


@app.post("/api/decode")
def decode(req: DecodeRequest):
    if len(req.scores) != 12:
        raise HTTPException(status_code=400, detail="scores must have length 12")
    return _decode_detail(req.scores)


@app.post("/api/simulate")
def simulate(req: SimulateRequest):
    target = req.target.upper()[:1]
    if target not in CHARS:
        raise HTTPException(status_code=400, detail=f"unknown character {req.target!r}")
    n_reps = int(np.clip(req.n_reps, 1, 15))

    rng = np.random.default_rng(req.seed)
    codes, _reps = make_sequence(n_reps, rng)
    col_code, row_code = char_to_codes(target)

    scores = rng.normal(0.0, req.noise / np.sqrt(n_reps), size=12)
    scores[col_code - 1] += 1.0
    scores[row_code - 1] += 1.0

    result = _decode_detail(scores)
    return {
        "target": target,
        "source": "synthetic",
        "decision": result["decision"],
        "selected_symbol": result["selected_symbol"],
        "predicted": result["char"],
        "correct": result["char"] == target,
        "col_code": result["col_code"],
        "row_code": result["row_code"],
        "n_reps": n_reps,
        "sequence": codes.tolist(),
        "scores": scores.tolist(),
    }


@app.get("/")
def index():
    return FileResponse(os.path.join(FRONTEND_DIR, "classic.html"))


@app.get("/static/style.css", include_in_schema=False)
def stylesheet():
    return FileResponse(os.path.join(FRONTEND_DIR, "style.css"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
