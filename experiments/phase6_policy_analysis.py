"""Reproduce the Phase 6 exploratory EXP-02 character error comparisons."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from models.evaluation.metrics import paired_wilcoxon_report

ROOT = Path(__file__).resolve().parent
POLICY = "neurobridge_cal_bounded_lm"


def main():
    data = pd.read_csv(ROOT / "results/exp02_communicator_simulation.csv")
    results = []
    for (decoder, suite), group in data.groupby(["dataset", "suite"]):
        scores = group.pivot(index="subject", columns="policy", values="cer")
        if set(scores.index) != set(range(1, 9)):
            raise ValueError("Expected the eight archived participants")
        for baseline in ("naive_unbounded_lm", "cal_bds_eeg"):
            summary = paired_wilcoxon_report(scores[baseline], scores[POLICY])
            # Equal character-count differences can differ by floating point roundoff.
            delta = np.round(scores[POLICY] - scores[baseline], 12)
            nonzero = delta[delta != 0]
            ranks = rankdata(abs(nonzero))
            observed = abs(np.sign(nonzero) @ ranks)
            signs = np.array(list(product((-1, 1), repeat=len(ranks))))
            p = np.mean(abs(signs @ ranks) >= observed)
            results.append((decoder, suite, baseline, summary, p))

    order = np.argsort([row[-1] for row in results])
    adjusted = np.zeros(len(results))
    running = 0
    for k, i in enumerate(order):
        running = max(running, (len(results) - k) * results[i][-1])
        adjusted[i] = min(1, running)

    print("| Decoder | Suite | Comparison policy | CER difference (pp) | 95% CI (pp) | Exact p | Holm p |")
    print("|---|---|---|---:|---:|---:|---:|")
    for (decoder, suite, baseline, s, p), adj in zip(results, adjusted, strict=True):
        print(
            f"| {decoder} | {suite} | {baseline} | {100 * s['mean_delta']:+.2f} "
            f"| {100 * s['ci95_low']:+.2f} to {100 * s['ci95_high']:+.2f} | {p:.4f} | {adj:.4f} |"
        )


if __name__ == "__main__":
    main()
