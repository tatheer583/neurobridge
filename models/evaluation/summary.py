"""Identical grouping and AUC coverage for EXP-01 reports, plots and dashboard."""

import pandas as pd


def summarize_benchmarks(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "paradigm", "model", "causal_filter", "alignment"]
    return (
        frame.assign(roc_auc=pd.to_numeric(frame["roc_auc"], errors="raise"))
        .groupby(keys, as_index=False)
        .agg(
            n_subjects=("subject", "nunique"),
            roc_auc=("roc_auc", "mean"),
            auc_valid=("roc_auc", "count"),
            auc_total=("roc_auc", "size"),
            balanced_accuracy=("balanced_accuracy", "mean"),
            ece_raw=("ece_raw", "mean"),
            ece_cal=("ece_cal", "mean"),
            inference_ms=("inference_ms", "mean"),
        )
        .sort_values(["paradigm", "dataset", "roc_auc"], ascending=[True, True, False])
    )


def format_auc(row) -> str:
    value = f"{row.roc_auc:.3f}" if row.auc_valid else "Unavailable"
    return f"{value} ({row.auc_valid}/{row.auc_total})"
