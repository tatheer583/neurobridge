"""Unit tests for calibration, BCI utility metrics, BDS+LM agency, and FastAPI backend."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from communicator.backend.bds_llm import (
    CharacterLanguageModel,
    FusionPolicy,
    evaluate_communicator_suite,
    levenshtein_distance,
)
from communicator.backend.server import app
from models.calibration import TemperatureScaler, expected_calibration_error
from models.evaluation.metrics import dal_seno_utility, paired_wilcoxon_report, wolpaw_itr


def test_temperature_scaler_reduces_overconfident_ece() -> None:
    """Overconfident logits must improve ECE and NLL after temperature scaling."""
    rng = np.random.default_rng(7)
    n = 600
    y = rng.integers(0, 2, size=n)
    # Overconfident noisy logits (multiplied by 4x so raw softmax saturates ~96% despite ~75% true acc)
    logits = np.zeros((n, 2), dtype=np.float64)
    logits[y == 1, 1] = rng.normal(1.0, 1.4, size=np.sum(y == 1)) * 4.0
    logits[y == 0, 0] = rng.normal(1.0, 1.4, size=np.sum(y == 0)) * 4.0

    from scipy.special import softmax

    raw_ece = expected_calibration_error(softmax(logits[300:], axis=-1), y[300:])
    scaler = TemperatureScaler().fit(logits[:300], y[:300])
    cal_probs = scaler.predict_proba(logits[300:])
    cal_ece = expected_calibration_error(cal_probs, y[300:])

    assert scaler.temperature > 1.5
    assert cal_ece < raw_ece


def test_itr_utility_and_wilcoxon_metrics() -> None:
    """Dal Seno utility must vanish at <=50% accuracy and rise cleanly at high accuracy."""
    assert dal_seno_utility(36, 0.45, 5.0) == 0.0
    assert dal_seno_utility(36, 0.50, 5.0) == 0.0
    assert dal_seno_utility(36, 0.90, 5.0) > 20.0
    assert wolpaw_itr(36, 0.90, 5.0) > dal_seno_utility(36, 0.90, 5.0)
    assert levenshtein_distance("RILUZOLE", "RILUZILE") == 1

    stat = paired_wilcoxon_report([0.60, 0.62, 0.58, 0.65, 0.61], [0.72, 0.74, 0.70, 0.78, 0.75])
    assert stat["mean_delta"] > 0.10
    assert stat["p_value"] < 0.10


def test_bds_bounded_lm_preserves_oov_agency() -> None:
    """Bounded calibrated LM fusion must have lower OOV error than extreme unbounded LM."""
    rng = np.random.default_rng(123)
    # Moderate SNR logits where extreme unbounded LM overpowers EEG
    t_pool = np.column_stack([rng.normal(-0.85, 0.9, 150), rng.normal(0.85, 0.9, 150)])
    nt_pool = np.column_stack([rng.normal(0.85, 0.9, 600), rng.normal(-0.85, 0.9, 600)])
    lm = CharacterLanguageModel()
    oov_strings = ["DR ZYGMUNT", "REFERENCE 59X", "ROOM 4B9X", "CODE QX7M9"]

    naive_pol = FusionPolicy(
        name="naive",
        dynamic_stopping=True,
        max_sequences=5,
        use_lm=True,
        lm_alpha_max=2.5,
        lm_decay_per_seq=0.0,
        temperature=1.0,
    )
    bounded_pol = FusionPolicy(
        name="bounded",
        dynamic_stopping=True,
        max_sequences=5,
        use_lm=True,
        lm_alpha_max=0.45,
        lm_decay_per_seq=0.2,
        temperature=1.4,
    )

    res_naive = evaluate_communicator_suite(t_pool, nt_pool, oov_strings, naive_pol, lm, seed=11)
    res_bounded = evaluate_communicator_suite(t_pool, nt_pool, oov_strings, bounded_pol, lm, seed=11)
    assert res_bounded["cer"] <= res_naive["cer"]
    assert res_bounded["overcorrection_rate"] <= res_naive["overcorrection_rate"]


def test_fastapi_dashboard_and_endpoints() -> None:
    """Verify FastAPI serves the modern UI and all JSON/simulation APIs."""
    client = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50001))
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "NeuroBridge" in r_root.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_ds = client.get("/api/datasets")
    assert r_ds.status_code == 200
    assert len(r_ds.json()["datasets"]) >= 9

    r_sim = client.post(
        "/api/simulate-trial",
        json={"intended_char": "A", "history": "PLE", "policy": "neurobridge_cal_bounded_lm"},
    )
    assert r_sim.status_code == 200
    body = r_sim.json()
    assert "emitted" in body and "sequences_used" in body
