"""Distinguish missing classes from measured chance performance."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from communicator.backend import server
from models.evaluation import compute_classification_metrics, single_trial_auc


@pytest.mark.parametrize(("labels", "classes"), [([0, 0], 2), ([0, 1], 3)])
def test_undefined_auc_is_nullable(labels, classes):
    metrics = compute_classification_metrics(labels, np.zeros((2, classes)))
    assert metrics["roc_auc"] is None and metrics["roc_auc_reason"] == "missing_classes"
    json.dumps(metrics, allow_nan=False)
    assert single_trial_auc([0, 0], [0.1, 0.2]) is None


def test_chance_is_a_measurement():
    metrics = compute_classification_metrics([0, 1], np.zeros((2, 2)))
    assert metrics["roc_auc"] == 0.5 and metrics["roc_auc_reason"] is None


@pytest.mark.parametrize("invalid", [[0.1, 1], [-1, 1], [0], [0, 2]])
def test_malformed_labels_fail(invalid):
    with pytest.raises(ValueError):
        compute_classification_metrics(invalid, np.zeros((2, 2)))


def test_bad_probability_shape_fails():
    with pytest.raises(ValueError):
        compute_classification_metrics([0, 1], np.zeros((2, 3)), np.full((2, 2), 0.5))


@pytest.mark.parametrize("aucs", [[None, None], [None, 0.5]])
def test_coverage_reaches_json(tmp_path, monkeypatch, aucs):
    frame = pd.DataFrame(
        dict(
            dataset="fixture",
            model="test",
            alignment="none",
            paradigm="p300",
            subject=[1, 2],
            causal_filter=True,
            roc_auc=aucs,
            balanced_accuracy=0.5,
            ece_raw=0.1,
            ece_cal=0.1,
            inference_ms=1,
        )
    )
    frame.to_csv(tmp_path / "exp01_cross_subject_benchmark.csv", index=False)
    monkeypatch.setattr(server, "RESULTS_DIR", tmp_path)
    (row,) = (
        TestClient(server.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50001))
        .get("/api/benchmarks")
        .json()["exp01"]
    )
    assert row["roc_auc"] == aucs[1]
    assert row["auc_valid"] == int(aucs[1] is not None)
    assert row["auc_total"] == 2


def test_benchmark_run_cannot_overwrite_references(tmp_path, monkeypatch):
    from eeg.data import registry
    from models.training import run_benchmarks as runner

    monkeypatch.setattr(registry, "WORK_ROOT", tmp_path)
    monkeypatch.setattr(runner, "WORK_ROOT", tmp_path)
    monkeypatch.setattr(
        runner,
        "_try_load_cached_subjects",
        lambda dataset, **kw: [object()] if dataset == "kalunga2016_ssvep" else [],
    )
    rows = [
        dict(
            dataset="fixture",
            model="test",
            alignment="none",
            paradigm="ssvep",
            subject=1,
            causal_filter=True,
            roc_auc=None,
            roc_auc_reason="missing_classes",
            balanced_accuracy=0.5,
            ece_raw=0.1,
            ece_cal=0.1,
            inference_ms=1,
        )
    ]
    monkeypatch.setattr(runner, "_eval_ssvep", lambda *args, **kwargs: rows)
    result = runner.run_all_benchmarks()
    monkeypatch.setenv("NEUROBRIDGE_RUN_ID", result["run_id"])
    run = registry.benchmark_root()
    assert run.parent == tmp_path / "experiments" / "runs"
    assert "Unavailable (0/1)" in (run / "reports" / "benchmark_report.md").read_text(encoding="utf-8")
    assert not (tmp_path / "experiments" / "results").exists()
    assert not (run / "results" / "exp02_communicator_simulation.csv").exists()
    assert (run / "reports" / "figures" / "fig1_multiplatform_benchmark.png").is_file()
    monkeypatch.setenv("NEUROBRIDGE_RUN_ID", "../other")
    with pytest.raises(ValueError, match="Invalid"):
        registry.benchmark_root()
    monkeypatch.setenv("NEUROBRIDGE_RUN_ID", "20250101T120000000000Z")
    with pytest.raises(ValueError, match="complete"):
        registry.benchmark_root()
