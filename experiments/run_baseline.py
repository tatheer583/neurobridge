"""End-to-end P300 baseline experiment.

Examples
--------
Synthetic demo (no data needed)::

    python experiments/run_baseline.py --dataset synthetic --n-train 60 --n-test 30

BCI Competition III Data Set II (download and point at the .mat files)::

    python experiments/run_baseline.py --dataset bci3ds2 \
        --train-file data/Subject_A_Train.mat --test-file data/Subject_A_Test.mat
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eeg.io import load_bci_competition_iii  # noqa: E402
from eeg.synthetic import make_recording  # noqa: E402
from models.training import run_pipeline  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="NeuroBridge P300 baseline")
    ap.add_argument("--dataset", choices=["synthetic", "bci3ds2"], default="synthetic")
    ap.add_argument("--train-file", default=None)
    ap.add_argument("--test-file", default=None)
    ap.add_argument("--n-train", type=int, default=60)
    ap.add_argument("--n-test", type=int, default=30)
    ap.add_argument("--n-reps", type=int, default=15)
    ap.add_argument("--sfreq", type=float, default=240.0)
    ap.add_argument("--target-sfreq", type=float, default=64.0)
    ap.add_argument("--n-components", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.dataset == "synthetic":
        train_rec = make_recording(
            n_chars=args.n_train, n_reps=args.n_reps,
            sfreq=args.sfreq, seed=args.seed,
        )
        test_rec = make_recording(
            n_chars=args.n_test, n_reps=args.n_reps,
            sfreq=args.sfreq, seed=args.seed + 1,
        )
        dataset_desc = f"synthetic (train={args.n_train}, test={args.n_test})"
    else:
        if not args.train_file or not args.test_file:
            raise SystemExit("bci3ds2 requires --train-file and --test-file")
        train_rec = load_bci_competition_iii(args.train_file, sfreq=args.sfreq)
        test_rec = load_bci_competition_iii(args.test_file, sfreq=args.sfreq)
        if train_rec["target"] is None or test_rec["target"] is None or "?" in test_rec["char_labels"]:
            raise SystemExit("Scoring requires labeled training flashes and test TargetChar ground truth")
        dataset_desc = f"bci3ds2 ({os.path.basename(args.train_file)})"

    result = run_pipeline(
        train_rec,
        test_rec,
        n_components=args.n_components,
        target_sfreq=args.target_sfreq,
    )

    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset": dataset_desc,
        "config": {
            "n_components": args.n_components,
            "target_sfreq": args.target_sfreq,
            "n_reps": args.n_reps,
            "seed": args.seed,
        },
        "metrics": {
            "single_trial_auc": result["single_trial_auc"],
            "single_trial_auc_reason": result["single_trial_auc_reason"],
            "character_accuracy": result["character_accuracy"],
            "itr_bits_per_min": result["itr_bits_per_min"],
            "n_reps": result["n_reps"],
            "n_train_epochs": result["n_train_epochs"],
            "n_test_epochs": result["n_test_epochs"],
        },
        "accuracy_vs_repetitions": {
            int(k): float(v) for k, v in result["accuracy_vs_repetitions"].items()
        },
    }
    print(json.dumps(summary, indent=2))

    out = args.out
    if out is None:
        results_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "experiments", "results",
        )
        os.makedirs(results_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = os.path.join(results_dir, f"baseline_{args.dataset}_{stamp}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nSaved results -> {out}")
    return summary


if __name__ == "__main__":
    main()
