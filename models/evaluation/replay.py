"""Offline evaluation on complete recorded sequences, independent of text priors."""

import numpy as np
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def folds(n: int):
    if n < 3:
        raise ValueError("At least three people required")
    for test in range(n):
        val = (test + 1) % n
        yield [i for i in range(n) if i not in (test, val)], val, test


def posteriors(codes, log_odds):
    """One row plus one column per cell cancels a shared log-prior offset."""
    codes = np.asarray(codes)
    scores = np.asarray(log_odds, dtype=float)
    if codes.ndim != 3 or codes.shape[-1] != 12 or not np.all(np.sort(codes, axis=-1) == np.arange(12)):
        raise ValueError("Expected complete row-first flash permutations")
    if scores.size != codes.size or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per stimulus")
    ordered = np.take_along_axis(scores.reshape(codes.shape), codes.argsort(axis=-1), axis=-1)
    sums = np.cumsum(ordered, axis=1)
    cells = sums[:, :, :6, None] + sums[:, :, None, 6:]
    return softmax(cells.reshape(*codes.shape[:2], 36), axis=-1)


def decisions(probs, budget, threshold=None, abstain=False):
    if not 1 <= budget <= probs.shape[1]:
        raise ValueError("Sequence budget out of range")
    p = probs[:, :budget]
    chosen = np.full(len(p), budget - 1)
    rejected = np.zeros(len(p), dtype=bool)
    if threshold is not None:
        if not 0 < threshold <= 1:
            raise ValueError("Expected a probability threshold")
        hits = p.max(axis=-1) >= threshold
        hits[:, 0] = False
        passed = hits.any(axis=1)
        chosen[passed] = hits.argmax(axis=1)[passed]
        if abstain:
            rejected = ~passed
    elif abstain:
        raise ValueError("Abstention requires a threshold")
    answers = p[np.arange(len(p)), chosen].argmax(axis=-1)
    answers[rejected] = -1
    return answers, chosen + 1


def summarize(truth, answers, used):
    n = len(truth)
    answered = int((answers >= 0).sum())
    correct = int((answers == truth).sum())
    wrong = answered - correct
    return dict(
        attempts=n,
        correct=correct,
        wrong=wrong,
        declined=n - answered,
        coverage=answered / n,
        error_if_answered=wrong / answered if answered else None,
        wrong_per_attempt=wrong / n,
        correct_per_attempt=correct / n,
        mean_sequences=float(used.mean()),
    )


def fit_source(records, train):
    x = np.concatenate([records[i].features for i in train])
    y = np.concatenate([records[i].targets for i in train])
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(x, y)


def calibrations(decoder, val, test):
    from models.calibration import AffineCalibration, TemperatureScaler, brier_score, negative_log_likelihood

    source = decoder.predict_log_proba(val.features)
    raw = decoder.predict_log_proba(test.features)
    tau = TemperatureScaler().fit(source, val.targets).temperature
    affine = AffineCalibration().fit(source, val.targets)
    for name, scores in [("raw", raw), ("temperature", raw / tau), ("affine", affine.transform(raw))]:
        stats = dict(
            nll=negative_log_likelihood(scores, test.targets),
            brier=brier_score(softmax(scores, axis=1), test.targets),
        )
        yield name, stats, posteriors(test.codes, scores[:, 1] - scores[:, 0])


def evaluate(records):
    for train, v, i in folds(len(records)):
        decoder = fit_source(records, train)
        test = records[i]
        for method, stats, p in calibrations(decoder, records[v], test):
            policies = {f"fixed_{k}": decisions(p, k) for k in (1, 3, 5, 10)}
            policies["force"] = decisions(p, 10, 0.85)
            policies["decline"] = decisions(p, 10, 0.85, True)
            for name, (answers, used) in policies.items():
                yield dict(
                    fold=i + 1,
                    calibration=method,
                    policy=name,
                    **stats,
                    **summarize(test.truth, answers, used),
                )


def aggregate(rows):
    import pandas as pd

    frame = pd.DataFrame(rows)
    keys = ["calibration", "policy"]
    if frame.duplicated(keys + ["fold"]).any():
        raise ValueError("Duplicate replay fold")
    grouped = frame.groupby(keys)
    result = grouped.agg(
        people=("fold", "nunique"),
        attempts=("attempts", "sum"),
        correct=("correct", "sum"),
        wrong=("wrong", "sum"),
        declined=("declined", "sum"),
        coverage=("coverage", "mean"),
        correct_per_attempt=("correct_per_attempt", "mean"),
        min_correct_fraction=("correct_per_attempt", "min"),
        max_correct_fraction=("correct_per_attempt", "max"),
        mean_sequences=("mean_sequences", "mean"),
        flash_nll=("nll", "mean"),
        flash_brier=("brier", "mean"),
    )
    result["pooled_error_if_answered"] = result.wrong / (result.correct + result.wrong)
    return result.reset_index()
