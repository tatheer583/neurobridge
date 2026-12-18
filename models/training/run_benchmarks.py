"""Master NeuroBridge Training, Calibration & Multi-Platform Benchmark Runner (EXP-01 & EXP-02).

Trains real Riemannian, FBCCA, and PyTorch Braindecode (EEGNet, ShallowFBCSPNet) decoders
across all locally cached multi-platform datasets, audits causal vs. non-causal leakage (H1),
posterior calibration + BDS (H2), agency-preserving LM fusion (H3), and low-channel
Healthy -> Clinical ALS transfer (H4).

Each run writes its own checkpoints, CSVs, figures, and report beneath
experiments/runs/. Reference studies are read-only inputs to the dashboard.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from communicator.backend.bds_llm import (  # noqa: E402
    CharacterLanguageModel,
    FusionPolicy,
    evaluate_communicator_suite,
    load_aac_corpora,
)
from eeg.data.registry import WORK_ROOT, get_data_dir, load_registry  # noqa: E402
from models.baselines.decoders import (  # noqa: E402
    FBCCADecoder,
    RiemannianTSDecoder,
    XDawnRiemannianDecoder,
)
from models.calibration import TemperatureScaler, reliability_diagram_bins  # noqa: E402
from models.evaluation.metrics import (  # noqa: E402
    compute_classification_metrics,
    dal_seno_utility,
    paired_wilcoxon_report,
    wolpaw_itr,
)
from models.evaluation.summary import format_auc, summarize_benchmarks  # noqa: E402
from models.training.torch_trainer import TorchEEGDecoder, TrainConfig  # noqa: E402
from paradigms.loaders import SubjectEpochSet, apply_alignment, load_subject_epochs  # noqa: E402

console = Console()
ALS_8CH = ["Fz", "Cz", "Pz", "Oz", "P3", "P4", "PO7", "PO8"]
PHYSIO_MOTOR_16CH = [
    "Fc5.",
    "Fc3.",
    "Fc1.",
    "Fcz.",
    "Fc2.",
    "Fc4.",
    "Fc6.",
    "C5..",
    "C3..",
    "C1..",
    "Cz..",
    "C2..",
    "C4..",
    "C6..",
    "Cp3.",
    "Cp4.",
]


def _matched(a, b):
    return (
        len(a) >= 2
        and a["subject"].is_unique
        and b["subject"].is_unique
        and a["subject"].tolist() == b["subject"].tolist()
    )


def _stratified_train_cap(
    X: np.ndarray,
    y: np.ndarray,
    max_samples: int = 3600,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified cap on training folds only (test folds ALWAYS remain 100% intact)."""
    if len(y) <= max_samples:
        return X, y
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    per_class = max_samples // len(classes)
    chosen: list[np.ndarray] = []
    for c in classes:
        idx = np.where(y == c)[0]
        take = min(len(idx), per_class)
        chosen.append(rng.choice(idx, size=take, replace=False))
    sel = np.concatenate(chosen)
    rng.shuffle(sel)
    return X[sel], y[sel]


def _try_load_cached_subjects(
    dataset_id: str,
    max_subjects: int,
    causal: bool = True,
    target_sfreq: float | None = None,
    pick_channels: list[str] | None = None,
    tmin: float | None = None,
    tmax: float | None = None,
) -> list[SubjectEpochSet]:
    """Load cached subjects cleanly up to max_subjects."""
    get_data_dir(create=True)
    registry = load_registry()
    if dataset_id not in registry:
        return []
    meta = registry[dataset_id]
    loaded: list[SubjectEpochSet] = []
    for sid in range(1, min(meta.n_subjects, max_subjects) + 1):
        try:
            ds_set = load_subject_epochs(
                dataset_id=dataset_id,
                subject_id=sid,
                causal=causal,
                target_sfreq=target_sfreq,
                pick_channels=pick_channels,
                tmin=tmin,
                tmax=tmax,
            )
            if loaded and (
                ds_set.sfreq != loaded[0].sfreq
                or ds_set.channel_names != loaded[0].channel_names
                or ds_set.class_names != loaded[0].class_names
            ):
                raise ValueError("Incompatible subject layout, sampling rate or class order")
            loaded.append(ds_set)
        except Exception as exc:
            console.print(f"[yellow]Skipped {dataset_id} subject {sid} ({type(exc).__name__})[/yellow]")
            continue
    return loaded


def _loso_eval_p300(
    subjects: list[SubjectEpochSet],
    dataset_label: str,
    alignment_mode: str,
    model_kind: str,
    epochs_dl: int = 12,
    save_final_ckpt: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[int, tuple[np.ndarray, np.ndarray, float]]]:
    """Leave-One-Subject-Out cross-subject P300 training, calibration, and audit."""
    t0_stage = time.perf_counter()
    rows: list[dict[str, Any]] = []
    per_subj_logits: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}

    aligned_map = {s.subject_id: apply_alignment(s.X, mode=alignment_mode) for s in subjects}

    for test_idx, test_s in enumerate(subjects):
        train_pool = [s for i, s in enumerate(subjects) if i != test_idx]
        if len(train_pool) < 2:
            continue
        val_s = train_pool[-1]
        fit_pool = train_pool[:-1]

        X_tr_raw = np.concatenate([aligned_map[s.subject_id] for s in fit_pool], axis=0)
        y_tr_raw = np.concatenate([s.y for s in fit_pool], axis=0)
        X_tr, y_tr = _stratified_train_cap(X_tr_raw, y_tr_raw, max_samples=3200, seed=42 + test_idx)
        X_va, y_va = aligned_map[val_s.subject_id], val_s.y
        # Evaluation ALWAYS runs on 100% of untouched held-out subject epochs
        X_te = aligned_map[test_s.subject_id]
        y_te = test_s.y

        if model_kind == "xdawn_rg":
            dec = XDawnRiemannianDecoder(nfilter=4)
            dec.fit(X_tr, y_tr)
        elif model_kind == "eegnet":
            dec = TorchEEGDecoder(
                n_chans=X_tr.shape[1],
                n_outputs=2,
                n_times=X_tr.shape[2],
                sfreq=test_s.sfreq,
                config=TrainConfig(arch="eegnet", epochs=epochs_dl, batch_size=128, lr=3e-3, patience=4),
            )
            dec.fit(X_tr, y_tr, X_va, y_va)
        else:
            raise ValueError(model_kind)

        val_logits, _ = dec.predict_logits(X_va)
        scaler = TemperatureScaler().fit(val_logits, y_va)

        test_logits, infer_ms = dec.predict_logits(X_te)
        raw_m = compute_classification_metrics(y_te, test_logits)
        cal_probs = scaler.predict_proba(test_logits)
        cal_m = compute_classification_metrics(y_te, test_logits / scaler.temperature, cal_probs)

        per_subj_logits[test_s.subject_id] = (test_logits, y_te, scaler.temperature)
        rows.append(
            {
                "dataset": dataset_label,
                "paradigm": "p300",
                "subject": test_s.subject_id,
                "model": model_kind,
                "causal_filter": test_s.causal,
                "alignment": alignment_mode,
                "roc_auc": raw_m["roc_auc"],
                "roc_auc_reason": raw_m["roc_auc_reason"],
                "balanced_accuracy": raw_m["balanced_accuracy"],
                "ece_raw": raw_m["ece"],
                "ece_cal": cal_m["ece"],
                "brier_raw": raw_m["brier"],
                "brier_cal": cal_m["brier"],
                "nll_raw": raw_m["nll"],
                "nll_cal": cal_m["nll"],
                "temperature": scaler.temperature,
                "inference_ms": infer_ms,
                "n_channels": X_te.shape[1],
                "channel_names": json.dumps(test_s.channel_names),
                "n_epochs": len(y_te),
            }
        )

    if save_final_ckpt is not None and len(subjects) >= 2:
        X_all, y_all = _stratified_train_cap(
            np.concatenate([aligned_map[s.subject_id] for s in subjects[:-1]], axis=0),
            np.concatenate([s.y for s in subjects[:-1]], axis=0),
            max_samples=4000,
        )
        X_v, y_v = aligned_map[subjects[-1].subject_id], subjects[-1].y
        if model_kind == "xdawn_rg":
            final_dec = XDawnRiemannianDecoder(nfilter=4).fit(X_all, y_all)
        else:
            final_dec = TorchEEGDecoder(
                n_chans=X_all.shape[1],
                n_outputs=2,
                n_times=X_all.shape[2],
                sfreq=subjects[0].sfreq,
                config=TrainConfig(arch="eegnet", epochs=epochs_dl, batch_size=128, lr=3e-3, patience=4),
            ).fit(X_all, y_all, X_v, y_v)
        save_final_ckpt.parent.mkdir(parents=True, exist_ok=True)
        final_dec.save(str(save_final_ckpt))

    aucs = [r["roc_auc"] for r in rows if r["roc_auc"] is not None]
    mean_auc = f"{np.mean(aucs):.3f}" if aucs else "Unavailable"
    console.print(
        f"  [dim]✓ {dataset_label} | {model_kind} | {alignment_mode} "
        f"(causal={subjects[0].causal}): AUC={mean_auc} ({len(aucs)}/{len(rows)}) in {time.perf_counter() - t0_stage:.1f}s[/dim]"
    )
    return rows, per_subj_logits


def _loso_eval_mi(
    subjects: list[SubjectEpochSet],
    dataset_label: str,
    alignment_mode: str,
    model_kind: str,
    epochs_dl: int = 15,
    save_final_ckpt: Path | None = None,
) -> list[dict[str, Any]]:
    """Leave-One-Subject-Out cross-subject Motor Imagery training and calibration audit."""
    t0_stage = time.perf_counter()
    rows: list[dict[str, Any]] = []
    aligned_map = {s.subject_id: apply_alignment(s.X, mode=alignment_mode) for s in subjects}
    n_classes = int(max(int(np.max(s.y)) for s in subjects) + 1)

    for test_idx, test_s in enumerate(subjects):
        train_pool = [s for i, s in enumerate(subjects) if i != test_idx]
        if len(train_pool) < 2:
            continue
        val_s = train_pool[-1]
        fit_pool = train_pool[:-1]

        X_tr = np.concatenate([aligned_map[s.subject_id] for s in fit_pool], axis=0)
        y_tr = np.concatenate([s.y for s in fit_pool], axis=0)
        X_va = aligned_map[val_s.subject_id]
        y_va = val_s.y
        X_te = aligned_map[test_s.subject_id]
        y_te = test_s.y

        if model_kind == "riemannian_ts":
            dec = RiemannianTSDecoder().fit(X_tr, y_tr)
        elif model_kind in ("eegnet", "shallow"):
            dec = TorchEEGDecoder(
                n_chans=X_tr.shape[1],
                n_outputs=n_classes,
                n_times=X_tr.shape[2],
                sfreq=test_s.sfreq,
                config=TrainConfig(arch=model_kind, epochs=epochs_dl, batch_size=64, lr=2.5e-3, patience=5),
            ).fit(X_tr, y_tr, X_va, y_va)
        else:
            raise ValueError(model_kind)

        val_logits, _ = dec.predict_logits(X_va)
        scaler = TemperatureScaler().fit(val_logits, y_va)
        test_logits, infer_ms = dec.predict_logits(X_te)
        raw_m = compute_classification_metrics(y_te, test_logits)
        cal_probs = scaler.predict_proba(test_logits)
        cal_m = compute_classification_metrics(y_te, test_logits / scaler.temperature, cal_probs)

        rows.append(
            {
                "dataset": dataset_label,
                "paradigm": "motor_imagery",
                "subject": test_s.subject_id,
                "model": model_kind,
                "causal_filter": test_s.causal,
                "alignment": alignment_mode,
                "roc_auc": raw_m["roc_auc"],
                "roc_auc_reason": raw_m["roc_auc_reason"],
                "balanced_accuracy": raw_m["balanced_accuracy"],
                "ece_raw": raw_m["ece"],
                "ece_cal": cal_m["ece"],
                "brier_raw": raw_m["brier"],
                "brier_cal": cal_m["brier"],
                "nll_raw": raw_m["nll"],
                "nll_cal": cal_m["nll"],
                "temperature": scaler.temperature,
                "inference_ms": infer_ms,
                "n_channels": X_te.shape[1],
                "channel_names": json.dumps(test_s.channel_names),
                "n_epochs": len(y_te),
            }
        )

    if save_final_ckpt is not None and len(subjects) >= 2:
        X_all = np.concatenate([aligned_map[s.subject_id] for s in subjects[:-1]], axis=0)
        y_all = np.concatenate([s.y for s in subjects[:-1]], axis=0)
        X_v = aligned_map[subjects[-1].subject_id]
        y_v = subjects[-1].y
        if model_kind == "riemannian_ts":
            final_dec = RiemannianTSDecoder().fit(X_all, y_all)
        else:
            final_dec = TorchEEGDecoder(
                n_chans=X_all.shape[1],
                n_outputs=n_classes,
                n_times=X_all.shape[2],
                sfreq=subjects[0].sfreq,
                config=TrainConfig(arch=model_kind, epochs=epochs_dl, batch_size=64, lr=2.5e-3, patience=5),
            ).fit(X_all, y_all, X_v, y_v)
        save_final_ckpt.parent.mkdir(parents=True, exist_ok=True)
        final_dec.save(str(save_final_ckpt))

    mean_ba = float(np.mean([r["balanced_accuracy"] for r in rows])) if rows else 0.0
    console.print(
        f"  [dim]✓ {dataset_label} | {model_kind} | {alignment_mode} "
        f"(causal={subjects[0].causal}): BalAcc={mean_ba:.3f} in {time.perf_counter() - t0_stage:.1f}s[/dim]"
    )
    return rows


def _eval_ssvep(
    subjects: list[SubjectEpochSet],
    dataset_label: str,
    frequencies: list[float],
    windows_s: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate training-free FBCCA across multiple window durations with ITR and Utility."""
    t0_stage = time.perf_counter()
    if windows_s is None:
        windows_s = [0.75, 1.0, 1.5]
    rows: list[dict[str, Any]] = []
    n_classes = len(frequencies)

    for win_s in windows_s:
        for s in subjects:
            n_samp = min(s.X.shape[2], int(round(win_s * s.sfreq)))
            X_w = s.X[:, :, :n_samp]
            fbcca = FBCCADecoder(frequencies=frequencies, sfreq=s.sfreq)
            logits, infer_ms = fbcca.predict_logits(X_w)
            valid_mask = s.y < n_classes
            y_v = s.y[valid_mask]
            logits_v = logits[valid_mask]
            if len(y_v) == 0:
                continue

            m = compute_classification_metrics(y_v, logits_v)
            trial_dur = win_s + 0.5
            rows.append(
                {
                    "dataset": dataset_label,
                    "paradigm": "ssvep",
                    "subject": s.subject_id,
                    "model": f"fbcca_{win_s:.2f}s",
                    "causal_filter": s.causal,
                    "alignment": "training_free",
                    "roc_auc": m["roc_auc"],
                    "roc_auc_reason": m["roc_auc_reason"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "ece_raw": m["ece"],
                    "ece_cal": m["ece"],
                    "brier_raw": m["brier"],
                    "brier_cal": m["brier"],
                    "nll_raw": m["nll"],
                    "nll_cal": m["nll"],
                    "temperature": 1.0,
                    "inference_ms": infer_ms,
                    "wolpaw_itr_bpm": wolpaw_itr(n_classes, m["accuracy"], trial_dur),
                    "dal_seno_utility_bpm": dal_seno_utility(n_classes, m["accuracy"], trial_dur),
                    "n_channels": X_w.shape[1],
                    "channel_names": json.dumps(s.channel_names),
                    "n_epochs": len(y_v),
                }
            )
    console.print(
        f"  [dim]✓ {dataset_label} | FBCCA ({windows_s}): {len(rows)} evals in {time.perf_counter() - t0_stage:.1f}s[/dim]"
    )
    return rows


def _healthy_to_als_transfer(
    healthy_subjects: list[SubjectEpochSet],
    als_subjects: list[SubjectEpochSet],
    epochs_dl: int = 12,
) -> list[dict[str, Any]]:
    """Zero-shot clinical transfer: train on 8ch healthy P300, evaluate on 8 ALS patients."""
    t0_stage = time.perf_counter()
    rows: list[dict[str, Any]] = []
    if len(healthy_subjects) < 2 or not als_subjects:
        return rows

    for align_mode in ("none", "causal_oea"):
        h_aligned = [apply_alignment(s.X, mode=align_mode) for s in healthy_subjects]
        X_tr_raw = np.concatenate(h_aligned[:-1], axis=0)
        y_tr_raw = np.concatenate([s.y for s in healthy_subjects[:-1]], axis=0)
        X_tr, y_tr = _stratified_train_cap(X_tr_raw, y_tr_raw, max_samples=3200)
        X_va, y_va = h_aligned[-1], healthy_subjects[-1].y

        min_t = min(X_tr.shape[2], min(s.X.shape[2] for s in als_subjects))
        X_tr = X_tr[:, :, :min_t]
        X_va = X_va[:, :, :min_t]

        for model_kind in ("xdawn_rg", "eegnet"):
            if model_kind == "xdawn_rg":
                dec = XDawnRiemannianDecoder(nfilter=4).fit(X_tr, y_tr)
            else:
                dec = TorchEEGDecoder(
                    n_chans=X_tr.shape[1],
                    n_outputs=2,
                    n_times=min_t,
                    sfreq=als_subjects[0].sfreq,
                    config=TrainConfig(arch="eegnet", epochs=epochs_dl, batch_size=128, lr=3e-3, patience=4),
                ).fit(X_tr, y_tr, X_va, y_va)

            val_logits, _ = dec.predict_logits(X_va)
            scaler = TemperatureScaler().fit(val_logits, y_va)

            for als_s in als_subjects:
                X_als = apply_alignment(als_s.X[:, :, :min_t], mode=align_mode)
                logits, infer_ms = dec.predict_logits(X_als)
                raw_m = compute_classification_metrics(als_s.y, logits)
                cal_probs = scaler.predict_proba(logits)
                cal_m = compute_classification_metrics(als_s.y, logits / scaler.temperature, cal_probs)
                rows.append(
                    {
                        "dataset": "healthy_to_als_8ch_transfer",
                        "paradigm": "p300_clinical_transfer",
                        "subject": als_s.subject_id,
                        "model": model_kind,
                        "causal_filter": True,
                        "alignment": align_mode,
                        "roc_auc": raw_m["roc_auc"],
                        "roc_auc_reason": raw_m["roc_auc_reason"],
                        "balanced_accuracy": raw_m["balanced_accuracy"],
                        "ece_raw": raw_m["ece"],
                        "ece_cal": cal_m["ece"],
                        "brier_raw": raw_m["brier"],
                        "brier_cal": cal_m["brier"],
                        "nll_raw": raw_m["nll"],
                        "nll_cal": cal_m["nll"],
                        "temperature": scaler.temperature,
                        "inference_ms": infer_ms,
                        "n_channels": X_als.shape[1],
                        "channel_names": json.dumps(als_s.channel_names),
                        "n_epochs": len(als_s.y),
                    }
                )
    console.print(
        f"  [dim]✓ Zero-Shot Healthy->ALS transfer ({len(rows)} evals) in {time.perf_counter() - t0_stage:.1f}s[/dim]"
    )
    return rows


def _generate_figures(
    exp1_df: pd.DataFrame,
    exp2_df: pd.DataFrame,
    cal_sample_logits: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    figures_dir: Path,
) -> list[Path]:
    """Generate Matplotlib figures in the current run."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    saved: list[Path] = []

    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=180)
    summary = summarize_benchmarks(exp1_df)
    labels = [
        f"{r.dataset} ({r.model} | {r.alignment}) {r.auc_valid}/{r.auc_total}"
        for r in summary.itertuples()
    ]
    colors = [
        "#2563eb" if "causal_oea" in lbl else ("#10b981" if "training_free" in lbl else "#64748b")
        for lbl in labels
    ]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, summary["roc_auc"], color=colors, edgecolor="#0f172a", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlim(0, 1.03)
    ax.axvline(0.5, color="#ef4444", linestyle="--", linewidth=1, label="Chance (0.50)")
    ax.set_xlabel("Mean subject ROC-AUC (valid / total evaluations)", fontsize=10)
    ax.set_title(
        "NeuroBridge EXP-01: Multi-Platform Cross-Subject Decoding Benchmark", fontsize=12, fontweight="bold"
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    p1 = figures_dir / "fig1_multiplatform_benchmark.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    if cal_sample_logits is not None:
        from scipy.special import softmax

        logits, y_true, calibrated_logits = cal_sample_logits
        p_raw = softmax(logits, axis=-1)
        p_cal = softmax(calibrated_logits, axis=-1)
        c_raw, a_raw, _ = reliability_diagram_bins(p_raw, y_true, n_bins=10)
        c_cal, a_cal, _ = reliability_diagram_bins(p_cal, y_true, n_bins=10)

        fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=180)
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
        ax.plot(c_raw, a_raw, "o-", color="#ef4444", linewidth=2, label="Uncalibrated Raw Logits (tau=1.0)")
        ax.plot(
            c_cal, a_cal, "s-", color="#2563eb", linewidth=2, label="Temperature calibrated within fold"
        )
        ax.set_xlabel("Predicted Confidence", fontsize=10)
        ax.set_ylabel("Empirical Accuracy", fontsize=10)
        ax.set_title(
            "EXP-01 / H2: Zero-Calibration P300 Reliability Diagram (Clinical ALS)",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlim(0.45, 1.02)
        ax.set_ylim(0.45, 1.02)
        ax.legend(loc="upper left")
        fig.tight_layout()
        p2 = figures_dir / "fig2_calibration_reliability.png"
        fig.savefig(p2)
        plt.close(fig)
        saved.append(p2)

    if not exp2_df.empty:
        piv = exp2_df.groupby(["policy", "suite"], as_index=False)[
            ["dal_seno_utility_bpm", "cer", "overcorrection_rate", "mean_sequences"]
        ].mean()
        suite_a = piv[piv["suite"] == "suite_a_aac"].set_index("policy")
        suite_b = piv[piv["suite"] == "suite_b_oov"].set_index("policy")
        common = [p for p in suite_a.index if p in suite_b.index]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=180)
        x = np.arange(len(common))
        w = 0.36
        ax1.bar(
            x - w / 2, suite_a.loc[common, "dal_seno_utility_bpm"], w, label="Suite A (AAC)", color="#2563eb"
        )
        ax1.bar(
            x + w / 2,
            suite_b.loc[common, "dal_seno_utility_bpm"],
            w,
            label="Suite B (OOV Agency)",
            color="#10b981",
        )
        ax1.set_xticks(x)
        ax1.set_xticklabels(common, rotation=22, ha="right", fontsize=8)
        ax1.set_ylabel("Dal Seno Utility (bits/min)")
        ax1.set_title("Communication Utility (Higher = Better)", fontweight="bold")
        ax1.legend()

        ax2.bar(x - w / 2, suite_b.loc[common, "cer"] * 100.0, w, label="OOV CER (%)", color="#f59e0b")
        ax2.bar(
            x + w / 2,
            suite_b.loc[common, "overcorrection_rate"] * 100.0,
            w,
            label="LLM Overcorrection (%)",
            color="#ef4444",
        )
        ax2.set_xticks(x)
        ax2.set_xticklabels(common, rotation=22, ha="right", fontsize=8)
        ax2.set_ylabel("Error / Agency Violation (%)")
        ax2.set_title("Suite B OOV Agency Preservation (Lower = Better)", fontweight="bold")
        ax2.legend()

        fig.suptitle(
            "NeuroBridge EXP-02: BDS & Reliability-Weighted LLM Fusion (H2 & H3)",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout()
        p3 = figures_dir / "fig3_bds_llm_agency_tradeoff.png"
        fig.savefig(p3)
        plt.close(fig)
        saved.append(p3)

    return saved


def _write_markdown_report(
    exp1_df: pd.DataFrame,
    exp2_df: pd.DataFrame,
    stats_summary: dict[str, Any],
    figures: list[Path],
    duration_s: float,
    report_path: Path,
) -> None:
    """Write the empirical report for this run."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    agg1 = summarize_benchmarks(exp1_df)

    lines = [
        "# NeuroBridge Empirical Benchmark Report (EXP-01 & EXP-02)",
        "",
        "> **Generated automatically by `models/training/run_benchmarks.py`**  ",
        f"> **Total Runtime:** `{duration_s:.1f} s` | **Total Subject Evaluations:** `{len(exp1_df)}` (EXP-01) + `{len(exp2_df)}` (EXP-02)",
        "",
        "## 1. EXP-01 — Multi-Platform Cross-Subject Decoding & Calibration Summary",
        "",
        "| Dataset | Paradigm | Model | Causal | Alignment | Subj | ROC-AUC (valid/total) | Bal. Acc | ECE Raw | ECE Cal | Infer (ms) |",
        "| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in agg1.itertuples():
        lines.append(
            f"| `{r.dataset}` | {r.paradigm} | `{r.model}` | {r.causal_filter} | `{r.alignment}` | "
            f"{r.n_subjects} | **{format_auc(r)}** | {r.balanced_accuracy:.3f} | {r.ece_raw:.3f} | **{r.ece_cal:.3f}** | {r.inference_ms:.2f} |"
        )

    if not exp2_df.empty:
        agg2 = (
            exp2_df.groupby(["dataset", "policy", "suite"], as_index=False)
            .agg(
                char_acc=("char_accuracy", "mean"),
                cer=("cer", "mean"),
                overcorr=("overcorrection_rate", "mean"),
                mean_seq=("mean_sequences", "mean"),
                utility=("dal_seno_utility_bpm", "mean"),
                itr=("wolpaw_itr_bpm", "mean"),
                wpm=("effective_wpm", "mean"),
            )
            .sort_values(["dataset", "suite", "utility"], ascending=[True, True, False])
        )
        lines += [
            "",
            "## 2. EXP-02 — Closed-Loop Brain-to-LLM Speller & Agency Audit",
            "",
            "| Dataset | Policy | Suite | Char Acc | CER | Overcorr | Mean Seq | Utility (bpm) | Wolpaw ITR | Net WPM |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in agg2.itertuples():
            lines.append(
                f"| `{r.dataset}` | `{r.policy}` | `{r.suite}` | {r.char_acc:.3f} | {r.cer:.3f} | "
                f"{r.overcorr:.3f} | {r.mean_seq:.2f} | **{r.utility:.2f}** | {r.itr:.2f} | {r.wpm:.2f} |"
            )

    lines += [
        "",
        "## 3. Subject-Level Hypothesis Statistical Checks (Wilcoxon Signed-Rank)",
        "",
        "```json",
        json.dumps(stats_summary, indent=2),
        "```",
        "",
        "## 4. Generated Publication Figures",
        "",
    ]
    for fig_p in figures:
        rel = fig_p.relative_to(report_path.parent).as_posix()
        lines.append(f"- `{fig_p.name}`: ![{fig_p.stem}]({rel})")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_all_benchmarks(epochs_dl: int = 12) -> dict[str, Any]:
    """Execute the full multi-platform training, calibration, and communicator benchmark."""
    t_start = time.perf_counter()
    run = WORK_ROOT / "experiments" / "runs" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run.mkdir(parents=True, exist_ok=False)
    checkpoint_dir = run / "checkpoints"
    results_dir = run / "results"
    report_path = run / "reports" / "benchmark_report.md"
    figures_dir = report_path.parent / "figures"
    checkpoint_dir.mkdir()
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    exp1_rows: list[dict[str, Any]] = []
    exp2_rows: list[dict[str, Any]] = []
    stats_summary: dict[str, Any] = {}
    cal_sample_logits: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    # ------------------------------------------------------------------
    # 1. Clinical ALS P300 (BNCI2014_008) & Healthy P300 Transfer (BNCI2014_009)
    # ------------------------------------------------------------------
    console.rule("[bold cyan]1. P300 Paradigm — Clinical ALS (BNCI2014_008) & Healthy Transfer")
    als_causal = _try_load_cached_subjects(
        "als_p300", max_subjects=8, causal=True, target_sfreq=128.0, pick_channels=ALS_8CH
    )
    als_noncausal = _try_load_cached_subjects(
        "als_p300", max_subjects=8, causal=False, target_sfreq=128.0, pick_channels=ALS_8CH
    )
    console.print(
        f"Loaded [green]{len(als_causal)}[/green] clinical ALS P300 subjects (8 ch, resampled 128 Hz)."
    )

    als_eegnet_logits: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    als_rg_logits: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}

    if len(als_causal) >= 3:
        for mode in ("none", "causal_oea"):
            r, logits_map = _loso_eval_p300(
                als_causal,
                "als_p300",
                alignment_mode=mode,
                model_kind="xdawn_rg",
                save_final_ckpt=checkpoint_dir / "p300_als_xdawn_rg_oea.joblib"
                if mode == "causal_oea"
                else None,
            )
            exp1_rows.extend(r)
            if mode == "causal_oea":
                als_rg_logits = logits_map

            r_dl, dl_logits_map = _loso_eval_p300(
                als_causal,
                "als_p300",
                alignment_mode=mode,
                model_kind="eegnet",
                epochs_dl=epochs_dl,
                save_final_ckpt=checkpoint_dir / "p300_als_eegnet_oea.pth" if mode == "causal_oea" else None,
            )
            exp1_rows.extend(r_dl)
            if mode == "causal_oea":
                als_eegnet_logits = dl_logits_map

        if [s.subject_id for s in als_noncausal] == [s.subject_id for s in als_causal]:
            r_oracle, _ = _loso_eval_p300(
                als_noncausal, "als_p300", alignment_mode="batch_ea", model_kind="xdawn_rg"
            )
            exp1_rows.extend(r_oracle)

        if als_eegnet_logits:
            all_l = np.concatenate([v[0] for v in als_eegnet_logits.values()], axis=0)
            all_y = np.concatenate([v[1] for v in als_eegnet_logits.values()], axis=0)
            calibrated = np.concatenate([v[0] / v[2] for v in als_eegnet_logits.values()], axis=0)
            cal_sample_logits = (all_l, all_y, calibrated)

    healthy_p300 = _try_load_cached_subjects(
        "bnci2014_009_p300", max_subjects=5, causal=True, target_sfreq=128.0, pick_channels=ALS_8CH
    )
    if len(healthy_p300) >= 3:
        console.print(
            f"Loaded [green]{len(healthy_p300)}[/green] healthy P300 subjects (BNCI2014_009, 8ch overlap)."
        )
        r_hp, _ = _loso_eval_p300(
            healthy_p300,
            "bnci2014_009_p300",
            alignment_mode="causal_oea",
            model_kind="xdawn_rg",
            save_final_ckpt=checkpoint_dir / "p300_healthy_xdawn_rg_oea.joblib",
        )
        exp1_rows.extend(r_hp)
        if als_causal:
            exp1_rows.extend(_healthy_to_als_transfer(healthy_p300, als_causal, epochs_dl=epochs_dl))

    # ------------------------------------------------------------------
    # 2. Motor Imagery — BCI Comp IV 2a (NEMAR) & PhysioNet (MIT)
    # ------------------------------------------------------------------
    console.rule("[bold cyan]2. Motor Imagery — BCI Comp IV 2a (NEMAR) & PhysioNet (MIT)")
    mi_bcic = _try_load_cached_subjects("bciciv_2a", max_subjects=9, causal=True, target_sfreq=125.0)
    mi_bcic_nc = _try_load_cached_subjects("bciciv_2a", max_subjects=9, causal=False, target_sfreq=125.0)
    console.print(
        f"Loaded [green]{len(mi_bcic)}[/green] BCI Comp IV 2a subjects (22 ch, 125 Hz, 4-class MI)."
    )
    if len(mi_bcic) >= 3:
        for mode in ("none", "causal_oea"):
            exp1_rows.extend(
                _loso_eval_mi(
                    mi_bcic,
                    "bciciv_2a",
                    alignment_mode=mode,
                    model_kind="riemannian_ts",
                    save_final_ckpt=checkpoint_dir / "mi_bciciv2a_riemannian_oea.joblib"
                    if mode == "causal_oea"
                    else None,
                )
            )
        exp1_rows.extend(
            _loso_eval_mi(
                mi_bcic,
                "bciciv_2a",
                alignment_mode="causal_oea",
                model_kind="eegnet",
                epochs_dl=epochs_dl,
                save_final_ckpt=checkpoint_dir / "mi_bciciv2a_eegnet_oea.pth",
            )
        )
        exp1_rows.extend(
            _loso_eval_mi(
                mi_bcic,
                "bciciv_2a",
                alignment_mode="causal_oea",
                model_kind="shallow",
                epochs_dl=epochs_dl,
                save_final_ckpt=checkpoint_dir / "mi_bciciv2a_shallow_oea.pth",
            )
        )
        if [s.subject_id for s in mi_bcic_nc] == [s.subject_id for s in mi_bcic]:
            exp1_rows.extend(
                _loso_eval_mi(mi_bcic_nc, "bciciv_2a", alignment_mode="batch_ea", model_kind="riemannian_ts")
            )

    mi_physio = _try_load_cached_subjects(
        "physionet_mi", max_subjects=6, causal=True, pick_channels=PHYSIO_MOTOR_16CH
    )
    if len(mi_physio) >= 3:
        console.print(
            f"Loaded [green]{len(mi_physio)}[/green] PhysioNet EEGMMIDB subjects (16 sensorimotor ch)."
        )
        exp1_rows.extend(
            _loso_eval_mi(
                mi_physio,
                "physionet_mi",
                alignment_mode="causal_oea",
                model_kind="riemannian_ts",
                save_final_ckpt=checkpoint_dir / "mi_physionet_riemannian_oea.joblib",
            )
        )

    # ------------------------------------------------------------------
    # 3. SSVEP — Nakanishi2015 (UCSD/NEMAR) & Kalunga2016 (Zenodo)
    # ------------------------------------------------------------------
    console.rule("[bold cyan]3. SSVEP — Nakanishi2015 (12-target) & Kalunga2016 (Zenodo)")
    reg = load_registry()
    ssvep_nak = _try_load_cached_subjects("nakanishi2015_ssvep", max_subjects=9, causal=True)
    if ssvep_nak:
        console.print(
            f"Loaded [green]{len(ssvep_nak)}[/green] Nakanishi2015 SSVEP subjects (8 ch, 12-target)."
        )
        freqs_nak = reg["nakanishi2015_ssvep"].extra["frequencies_hz"]
        exp1_rows.extend(_eval_ssvep(ssvep_nak, "nakanishi2015_ssvep", freqs_nak, windows_s=[0.75, 1.0, 1.5]))

    ssvep_kal = _try_load_cached_subjects("kalunga2016_ssvep", max_subjects=4, causal=True)
    if ssvep_kal:
        console.print(f"Loaded [green]{len(ssvep_kal)}[/green] Zenodo Kalunga2016 SSVEP subjects (8 ch).")
        freqs_kal = reg["kalunga2016_ssvep"].extra["frequencies_hz"]
        exp1_rows.extend(_eval_ssvep(ssvep_kal, "kalunga2016_ssvep", freqs_kal, windows_s=[1.0, 1.5]))

    # ------------------------------------------------------------------
    # 4. EXP-02 — Closed-Loop Brain-to-LLM Speller & Agency Audit
    # ------------------------------------------------------------------
    console.rule("[bold cyan]4. EXP-02 — Closed-Loop BDS + Reliability-Weighted LLM Communicator")
    corpora = load_aac_corpora()
    lm = CharacterLanguageModel()

    for source_name, logits_dict in [
        ("als_p300_eegnet_oea", als_eegnet_logits),
        ("als_p300_xdawn_rg_oea", als_rg_logits),
    ]:
        if not logits_dict:
            continue
        for sid, (logits, y_true, cal_tau) in logits_dict.items():
            t_pool = logits[y_true == 1]
            nt_pool = logits[y_true == 0]
            if len(t_pool) < 10 or len(nt_pool) < 20:
                continue

            policies = [
                FusionPolicy(
                    name="fixed_5seq_eeg",
                    dynamic_stopping=False,
                    max_sequences=5,
                    use_lm=False,
                    temperature=cal_tau,
                ),
                FusionPolicy(
                    name="uncal_bds_eeg",
                    dynamic_stopping=True,
                    max_sequences=5,
                    stop_threshold=0.85,
                    use_lm=False,
                    temperature=1.0,
                ),
                FusionPolicy(
                    name="cal_bds_eeg",
                    dynamic_stopping=True,
                    max_sequences=5,
                    stop_threshold=0.85,
                    use_lm=False,
                    temperature=cal_tau,
                ),
                FusionPolicy(
                    name="naive_unbounded_lm",
                    dynamic_stopping=True,
                    max_sequences=5,
                    stop_threshold=0.85,
                    use_lm=True,
                    lm_alpha_max=1.35,
                    lm_decay_per_seq=0.0,
                    temperature=1.0,
                ),
                FusionPolicy(
                    name="neurobridge_cal_bounded_lm",
                    dynamic_stopping=True,
                    max_sequences=5,
                    stop_threshold=0.85,
                    use_lm=True,
                    lm_alpha_max=0.55,
                    lm_decay_per_seq=0.18,
                    temperature=cal_tau,
                ),
            ]
            for pol in policies:
                for suite_key, sentences in [
                    ("suite_a_aac", corpora["suite_a_in_distribution_aac"]),
                    ("suite_b_oov", corpora["suite_b_oov_agency_stress"]),
                ]:
                    res = evaluate_communicator_suite(
                        target_logits=t_pool,
                        nontarget_logits=nt_pool,
                        sentences=sentences,
                        policy=pol,
                        lm=lm,
                        seed=42 + sid,
                    )
                    exp2_rows.append(
                        {
                            "dataset": source_name,
                            "subject": sid,
                            "policy": pol.name,
                            "suite": suite_key,
                            "corpus_version": corpora["schema_version"],
                            **res,
                        }
                    )

    # ------------------------------------------------------------------
    # 5. Save CSVs, Compute Wilcoxon Stats, Generate Figures & Report
    # ------------------------------------------------------------------
    exp1_df = pd.DataFrame(exp1_rows)
    exp2_df = pd.DataFrame(exp2_rows)
    if exp1_df.empty:
        raise ValueError("No benchmark rows. Check cached datasets before training.")
    exp1_df["roc_auc"] = pd.to_numeric(exp1_df["roc_auc"], errors="raise")
    exp1_df.to_csv(results_dir / "exp01_cross_subject_benchmark.csv", index=False)
    if not exp2_df.empty:
        exp2_df.to_csv(results_dir / "exp02_communicator_simulation.csv", index=False)
    else:
        console.print("[yellow]No EXP-02 rows for this run.[/yellow]")

    if not exp1_df.empty:
        mi_none = exp1_df[
            (exp1_df["dataset"] == "bciciv_2a")
            & (exp1_df["model"] == "riemannian_ts")
            & (exp1_df["alignment"] == "none")
        ].sort_values("subject")
        mi_oea = exp1_df[
            (exp1_df["dataset"] == "bciciv_2a")
            & (exp1_df["model"] == "riemannian_ts")
            & (exp1_df["alignment"] == "causal_oea")
        ].sort_values("subject")
        if _matched(mi_none, mi_oea):
            stats_summary["H1_mi_causal_oea_vs_none_bal_acc"] = paired_wilcoxon_report(
                mi_none["balanced_accuracy"].to_numpy(), mi_oea["balanced_accuracy"].to_numpy()
            )
        als_dl = exp1_df[
            (exp1_df["dataset"] == "als_p300")
            & (exp1_df["model"] == "eegnet")
            & (exp1_df["alignment"] == "causal_oea")
        ].sort_values("subject")
        if len(als_dl) >= 2:
            stats_summary["H2_als_eegnet_ece_raw_vs_cal"] = paired_wilcoxon_report(
                als_dl["ece_raw"].to_numpy(), als_dl["ece_cal"].to_numpy()
            )

    if not exp2_df.empty:
        sub_naive = exp2_df[
            (exp2_df["dataset"] == "als_p300_eegnet_oea")
            & (exp2_df["suite"] == "suite_b_oov")
            & (exp2_df["policy"] == "naive_unbounded_lm")
        ].sort_values("subject")
        sub_nb = exp2_df[
            (exp2_df["dataset"] == "als_p300_eegnet_oea")
            & (exp2_df["suite"] == "suite_b_oov")
            & (exp2_df["policy"] == "neurobridge_cal_bounded_lm")
        ].sort_values("subject")
        if _matched(sub_naive, sub_nb):
            stats_summary["H3_oov_cer_naive_vs_neurobridge"] = paired_wilcoxon_report(
                sub_naive["cer"].to_numpy(), sub_nb["cer"].to_numpy()
            )
            stats_summary["H3_oov_overcorrection_naive_vs_neurobridge"] = paired_wilcoxon_report(
                sub_naive["overcorrection_rate"].to_numpy(), sub_nb["overcorrection_rate"].to_numpy()
            )

    (results_dir / "summary_stats.json").write_text(json.dumps(stats_summary, indent=2), encoding="utf-8")

    figures = _generate_figures(exp1_df, exp2_df, cal_sample_logits, figures_dir)
    duration_s = time.perf_counter() - t_start
    _write_markdown_report(exp1_df, exp2_df, stats_summary, figures, duration_s, report_path)
    # Only complete runs may be selected as dashboard inputs.
    manifest = {
        "run_id": run.name,
        "source": "offline_research",
        "exp01_rows": len(exp1_df),
        "exp02_rows": len(exp2_df),
        "figures": [p.name for p in figures],
    }
    pending = run / "manifest.tmp"
    pending.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pending.replace(run / "manifest.json")

    tbl = Table(title=f"NeuroBridge Multi-Platform Training Complete ({duration_s:.1f}s)")
    tbl.add_column("Dataset")
    tbl.add_column("Model")
    tbl.add_column("Align")
    tbl.add_column("ROC-AUC", justify="right")
    tbl.add_column("Bal.Acc", justify="right")
    tbl.add_column("ECE Raw->Cal", justify="right")
    for r in summarize_benchmarks(exp1_df).itertuples():
        tbl.add_row(
            r.dataset,
            r.model,
            r.alignment,
            format_auc(r),
            f"{r.balanced_accuracy:.3f}",
            f"{r.ece_raw:.3f} -> {r.ece_cal:.3f}",
        )
    console.print(tbl)
    console.print(f"[bold green]Saved report:[/bold green] {report_path}")
    return {"run_id": run.name, "exp1_rows": len(exp1_df), "exp2_rows": len(exp2_df), "figures": [str(f) for f in figures]}


if __name__ == "__main__":
    run_all_benchmarks()
