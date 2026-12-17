"""FastAPI + WebSocket backend for the NeuroBridge Real-Time BCI Communicator & Analytics UI."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy.special import log_softmax, logsumexp

from communicator.backend.bds_llm import (
    MATRIX_COLS,
    MATRIX_ROWS,
    SPELLER_ALPHABET,
    SPELLER_INDEX,
    CharacterLanguageModel,
    FusionPolicy,
    load_aac_corpora,
    matrix_text,
    simulate_speller_trial,
)
from eeg.data.registry import REPO_ROOT, get_data_dir, load_platform_ecosystem, load_registry

FRONTEND_DIR = REPO_ROOT / "communicator" / "frontend"
RESULTS_DIR = REPO_ROOT / "experiments" / "results"
FIGURES_DIR = REPO_ROOT / "experiments" / "reports" / "figures"
CHECKPOINT_DIR = REPO_ROOT / "models" / "checkpoints"

app = FastAPI(
    title="NeuroBridge Real-Time BCI Communicator",
    version="0.1.0",
    description="Calibration-free, uncertainty-calibrated Brain-to-LLM BCI research platform.",
)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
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
    """Generate realistic P300 target/non-target logit pools calibrated to ALS-like SNR."""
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
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    data_dir = get_data_dir(create=False)
    ckpts = sorted(p.name for p in CHECKPOINT_DIR.glob("*")) if CHECKPOINT_DIR.exists() else []
    exp1_exists = (RESULTS_DIR / "exp01_cross_subject_benchmark.csv").exists()
    exp2_exists = (RESULTS_DIR / "exp02_communicator_simulation.csv").exists()
    return {
        "status": "ok",
        "service": "neurobridge",
        "version": "0.1.0",
        "data_dir": str(data_dir),
        "trained_checkpoints": ckpts,
        "benchmarks_available": {"exp01": exp1_exists, "exp02": exp2_exists},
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


@app.get("/api/benchmarks")
def api_benchmarks() -> JSONResponse:
    exp1_path = RESULTS_DIR / "exp01_cross_subject_benchmark.csv"
    exp2_path = RESULTS_DIR / "exp02_communicator_simulation.csv"
    stats_path = RESULTS_DIR / "summary_stats.json"

    exp1_summary: list[dict[str, Any]] = []
    if exp1_path.exists():
        df1 = pd.read_csv(exp1_path)
        agg1 = (
            df1.groupby(["dataset", "paradigm", "model", "causal_filter", "alignment"], as_index=False)
            .agg(
                n_subjects=("subject", "nunique"),
                roc_auc=("roc_auc", "mean"),
                balanced_accuracy=("balanced_accuracy", "mean"),
                ece_raw=("ece_raw", "mean"),
                ece_cal=("ece_cal", "mean"),
                inference_ms=("inference_ms", "mean"),
            )
            .round(4)
        )
        exp1_summary = agg1.to_dict(orient="records")

    exp2_summary: list[dict[str, Any]] = []
    if exp2_path.exists():
        df2 = pd.read_csv(exp2_path)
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
    return JSONResponse({"exp01": exp1_summary, "exp02": exp2_summary, "stats": stats, "figures": figs})


@app.post("/api/simulate-trial")
def api_simulate_trial(req: TrialRequest) -> dict[str, Any]:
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
        ),
    )


@app.websocket("/ws/speller")
async def ws_speller(ws: WebSocket) -> None:
    """Stream sequence-by-sequence Bayesian Dynamic Stopping posterior updates to the live UI."""
    await ws.accept()
    try:
        while True:
            raw_msg = await ws.receive_text()
            payload = json.loads(raw_msg)
            intended = str(payload.get("intended_char", "E")).upper().replace(" ", "_")[:1]
            history = str(payload.get("history", ""))
            tau = float(payload.get("temperature", 1.4))
            alpha_max = float(payload.get("lm_alpha_max", 0.55))
            bounded = bool(payload.get("bounded_lm", True))
            max_seq = int(payload.get("max_sequences", 5))

            t_pool, nt_pool = _synthetic_calibrated_pools(snr_scale=float(payload.get("snr_scale", 1.6)))
            rng = np.random.default_rng()
            target_idx = SPELLER_INDEX.get(intended, 0)
            t_row, t_col = target_idx // MATRIX_COLS, target_idx % MATRIX_COLS

            n_sym = len(SPELLER_ALPHABET)
            lm_log_p = _LM.next_char_log_probs(history)
            eeg_ll = np.zeros(n_sym, dtype=np.float64)

            for seq in range(1, max_seq + 1):
                for r in range(MATRIX_ROWS):
                    logit = (
                        t_pool[rng.integers(0, len(t_pool))]
                        if r == t_row
                        else nt_pool[rng.integers(0, len(nt_pool))]
                    )
                    lp = log_softmax(logit / max(tau, 0.1))
                    for c in range(MATRIX_COLS):
                        eeg_ll[r * MATRIX_COLS + c] += float(lp[1] - lp[0])
                for c in range(MATRIX_COLS):
                    logit = (
                        t_pool[rng.integers(0, len(t_pool))]
                        if c == t_col
                        else nt_pool[rng.integers(0, len(nt_pool))]
                    )
                    lp = log_softmax(logit / max(tau, 0.1))
                    for r in range(MATRIX_ROWS):
                        eeg_ll[r * MATRIX_COLS + c] += float(lp[1] - lp[0])

                alpha_t = max(0.0, alpha_max * (1.0 - (0.18 if bounded else 0.0) * (seq - 1)))
                log_post = eeg_ll + alpha_t * lm_log_p
                log_post -= logsumexp(log_post)
                probs = np.exp(log_post)

                top_idx = np.argsort(probs)[::-1][:5]
                top_dict = {SPELLER_ALPHABET[i]: round(float(probs[i]), 4) for i in top_idx}
                best_p = float(probs[top_idx[0]])
                decision = "emit" if (best_p >= 0.85 or seq == max_seq) else "continue"

                await ws.send_json(
                    {
                        "repetition_k": seq,
                        "decision": decision,
                        "selected_symbol": SPELLER_ALPHABET[int(top_idx[0])] if decision == "emit" else None,
                        "top_posteriors": top_dict,
                        "all_posteriors": [round(float(p), 4) for p in probs],
                        "lm_prior_weight_alpha": round(alpha_t, 3),
                        "decoder_temperature_tau": round(tau, 3),
                        "highlight_row": t_row,
                        "highlight_col": t_col,
                    }
                )
                if decision == "emit":
                    break
                await asyncio.sleep(0.32)
    except WebSocketDisconnect:
        return
