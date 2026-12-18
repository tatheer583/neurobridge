"""FastAPI + WebSocket backend for the NeuroBridge Real-Time BCI Communicator & Analytics UI."""

from __future__ import annotations

import asyncio
import json
import secrets
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from communicator.backend.bds_llm import (
    SPELLER_ALPHABET,
    CharacterLanguageModel,
    FusionPolicy,
    load_aac_corpora,
    matrix_text,
    simulate_speller_trial,
)
from communicator.backend.local import LocalResearchOnly
from eeg.data.registry import (
    REFERENCE_ROOT,
    REPO_ROOT,
    WORK_ROOT,
    benchmark_root,
    load_platform_ecosystem,
    load_registry,
)
from models.evaluation.summary import summarize_benchmarks

FRONTEND_DIR = REPO_ROOT / "communicator" / "frontend"
RESULTS_DIR = REFERENCE_ROOT / "experiments" / "results"
BENCHMARK_ROOT = benchmark_root()
REFERENCE = BENCHMARK_ROOT == REFERENCE_ROOT / "experiments"
FIGURES_DIR = BENCHMARK_ROOT / "reports" / "figures"
CHECKPOINT_DIR = (WORK_ROOT / "models" if REFERENCE else BENCHMARK_ROOT) / "checkpoints"


def benchmark_results():
    return RESULTS_DIR if REFERENCE else BENCHMARK_ROOT / "results"

app = FastAPI(
    title="NeuroBridge Research Simulator",
    version="0.1.0",
    description="Synthetic P300 simulator and offline benchmark summaries.",
)
app.add_middleware(LocalResearchOnly)
_SOCKET_TOKEN = secrets.token_urlsafe(32)
if FIGURES_DIR.is_dir():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

_LM = CharacterLanguageModel()


class TrialRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    intended_char: str = "E"
    history: str = Field(default="", max_length=2048)
    policy: Literal[
        "fixed_5seq_eeg", "uncal_bds_eeg", "cal_bds_eeg", "naive_unbounded_lm", "neurobridge_cal_bounded_lm"
    ] = "neurobridge_cal_bounded_lm"
    temperature: float = Field(default=1.4, ge=0.1, le=10)
    lm_alpha_max: float = Field(default=0.55, ge=0, le=3)
    snr_scale: float = Field(default=1.6, ge=0, le=5)
    max_sequences: int = Field(default=5, ge=1, le=15, strict=True)

    seed: int | None = Field(default=None, ge=0, le=2**32 - 1, strict=True)

    @field_validator("intended_char")
    @classmethod
    def target(cls, value):
        if len(value) != 1:
            raise ValueError("Expected one symbol")
        return matrix_text(value)

    @field_validator("history")
    @classmethod
    def history_text(cls, value):
        return matrix_text(value) if value else ""


def _synthetic_calibrated_pools(snr_scale: float = 1.6, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate Gaussian logit pools for demonstration only."""
    rng = np.random.default_rng(seed)
    t_logits = np.column_stack(
        [rng.normal(-0.5 * snr_scale, 0.9, 120), rng.normal(0.5 * snr_scale, 0.9, 120)]
    )
    nt_logits = np.column_stack(
        [rng.normal(0.5 * snr_scale, 0.9, 480), rng.normal(-0.5 * snr_scale, 0.9, 480)]
    )
    return t_logits, nt_logits


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    response = FileResponse(FRONTEND_DIR / "index.html", headers={"Cache-Control": "no-store"})
    response.set_cookie("nb_simulator", _SOCKET_TOKEN, path="/ws/speller", httponly=True, samesite="strict")
    return response


@app.get("/board", include_in_schema=False)
def board() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "board.html", headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health() -> dict[str, Any]:
    ckpts = sorted(p.name for p in CHECKPOINT_DIR.glob("*")) if CHECKPOINT_DIR.exists() else []
    exp1_exists = (benchmark_results() / "exp01_cross_subject_benchmark.csv").exists()
    exp2_exists = (benchmark_results() / "exp02_communicator_simulation.csv").exists()
    return {
        "status": "ok",
        "service": "neurobridge",
        "version": "0.1.0",
        "checkpoint_count": len(ckpts),
        "simulation_only": True,
        "benchmarks_available": {
            "exp01": exp1_exists,
            "exp02": exp2_exists,
            "exp03": (RESULTS_DIR / "exp03_ordered.csv").is_file(),
            "exp04": (RESULTS_DIR / "exp04_personalization.csv").is_file(),
        },
    }


@app.get("/api/datasets")
def api_datasets() -> dict[str, Any]:
    reg = load_registry()
    eco = load_platform_ecosystem()
    return {
        "datasets": [m.model_dump() for m in reg.values()],
        "ecosystem": eco,
        "aac_corpora": load_aac_corpora(),
    }


@app.get("/api/personalization")
def personalization_summary():
    path = RESULTS_DIR / "exp04_personalization.csv"
    if not path.exists():
        return []
    return json.loads(pd.read_csv(path).to_json(orient="records"))


@app.get("/api/replay")
def replay_summary():
    path = RESULTS_DIR / "exp03_ordered.csv"
    if not path.exists():
        return []
    return json.loads(pd.read_csv(path).to_json(orient="records"))


@app.get("/api/benchmarks")
def api_benchmarks() -> JSONResponse:
    exp1_path = benchmark_results() / "exp01_cross_subject_benchmark.csv"
    exp2_path = benchmark_results() / "exp02_communicator_simulation.csv"
    stats_path = benchmark_results() / "summary_stats.json"

    exp1_summary: list[dict[str, Any]] = []
    if exp1_path.exists():
        df1 = pd.read_csv(exp1_path)
        agg1 = summarize_benchmarks(df1).round(4)
        exp1_summary = json.loads(agg1.to_json(orient="records"))

    corpus_version = None
    exp2_summary: list[dict[str, Any]] = []
    if exp2_path.exists():
        df2 = pd.read_csv(exp2_path)
        corpus_version = str(df2["corpus_version"].iloc[0]) if "corpus_version" in df2 and len(df2) else "1.0"
        agg2 = (
            df2.groupby(["dataset", "policy", "suite"], as_index=False)
            .agg(
                char_accuracy=("char_accuracy", "mean"),
                cer=("cer", "mean"),
                overcorrection_rate=("overcorrection_rate", "mean"),
                mean_sequences=("mean_sequences", "mean"),
                dal_seno_utility_bpm=("dal_seno_utility_bpm", "mean"),
                wolpaw_itr_bpm=("wolpaw_itr_bpm", "mean"),
                effective_wpm=("effective_wpm", "mean"),
            )
            .round(4)
        )
        exp2_summary = agg2.to_dict(orient="records")

    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    figs = [f"/figures/{p.name}" for p in sorted(FIGURES_DIR.glob("*.png"))]
    return JSONResponse(
        {
            "exp01": exp1_summary,
            "exp02": exp2_summary,
            "run_id": None if REFERENCE else BENCHMARK_ROOT.name,
            "corpus_version": corpus_version,
            "stats": stats,
            "figures": figs,
        }
    )


@app.post("/api/simulate-trial")
def api_simulate_trial(req: TrialRequest) -> dict[str, Any]:
    return _trial(req)


def _trial(req: TrialRequest, trace=None):
    t_pool, nt_pool = _synthetic_calibrated_pools(snr_scale=req.snr_scale)
    ch = req.intended_char.upper()[:1] or "E"
    if ch == " ":
        ch = "_"
    pol = FusionPolicy(
        name=req.policy,
        dynamic_stopping=req.policy != "fixed_5seq_eeg",
        max_sequences=5 if req.policy == "fixed_5seq_eeg" else req.max_sequences,
        stop_threshold=0.85,
        use_lm="lm" in req.policy,
        lm_alpha_max=req.lm_alpha_max if "lm" in req.policy else 0.0,
        lm_decay_per_seq=0.18 if req.policy == "neurobridge_cal_bounded_lm" else 0.0,
        temperature=req.temperature
        if req.policy in ("cal_bds_eeg", "neurobridge_cal_bounded_lm", "fixed_5seq_eeg")
        else 1.0,
    )
    rng = np.random.default_rng(req.seed)
    return dict(
        source="synthetic",
        **simulate_speller_trial(
            intended_char=ch,
            history=req.history,
            target_logits_pool=t_pool,
            nontarget_logits_pool=nt_pool,
            policy=pol,
            lm=_LM,
            rng=rng,
            trace=trace,
        ),
    )


@app.websocket("/ws/speller")
async def ws_speller(ws: WebSocket) -> None:
    """Stream synthetic evidence only to a browser that opened this simulator."""
    token = ws.cookies.get("nb_simulator", "")
    if not token.isascii() or not secrets.compare_digest(token, _SOCKET_TOKEN):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        while True:
            raw_msg = await ws.receive_text()
            try:
                if len(raw_msg) > 16384:
                    raise ValueError("Message too long")
                payload = json.loads(raw_msg)
                if not isinstance(payload, dict):
                    raise ValueError("Expected an object")
                if "bounded_lm" in payload:
                    bounded = payload.pop("bounded_lm")
                    if type(bounded) is not bool or "policy" in payload:
                        raise ValueError("Invalid policy")
                    payload["policy"] = "neurobridge_cal_bounded_lm" if bounded else "naive_unbounded_lm"
                request = TrialRequest.model_validate(payload)
            except (ValueError, RecursionError):
                await ws.send_json({"decision": "error", "message": "Check symbol and simulation settings"})
                continue
            frames = []
            result = _trial(request, frames)
            for index, frame in enumerate(frames):
                probs = np.array(frame["all_posteriors"])
                last = index == len(frames) - 1
                frame.update(
                    source="synthetic",
                    decision="emit" if last else "continue",
                    selected_symbol=result["emitted"] if last else None,
                    threshold_met=last and result["threshold_met"],
                    top_posteriors={
                        SPELLER_ALPHABET[j]: float(probs[j]) for j in np.argsort(-probs, kind="stable")[:5]
                    },
                )
                await ws.send_json(frame)
                if not last:
                    await asyncio.sleep(0.32)
    except WebSocketDisconnect:
        return
