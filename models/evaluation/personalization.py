"""Within-session adaptation on BNCI 008. Keep calibration and evaluation chronological."""

import numpy as np
import pandas as pd

from eeg.data.bnci008 import Recording
from models.evaluation.replay import decisions, fit_source, posteriors


def block(record, start, stop):
    if not 0 <= start < stop <= len(record.truth):
        raise ValueError("Invalid selection range")
    width = record.codes.shape[1] * record.codes.shape[2]
    flashes = slice(start * width, stop * width)
    return Recording(
        record.features[flashes], record.targets[flashes], record.codes[start:stop], record.truth[start:stop]
    )


def score_person(records, index):
    population = fit_source(records, [i for i in range(len(records)) if i != index])
    person = records[index]
    test = block(person, 15, 35)
    base = population.decision_function(test.features)
    scores = {("population", 0): base}
    for count in (5, 10, 15):
        prefix = block(person, 0, count)
        decoder = fit_source([prefix], [0])
        local = decoder.decision_function(test.features)
        scores["personal", count] = local
        scores["blend", count] = (base + local) / 2
    for (method, n), gap in scores.items():
        p = posteriors(test.codes, gap)
        for budget in (5, 10):
            answers, _ = decisions(p, budget)
            yield (budget, method, n), int((answers == test.truth).sum())


def comparison(records):
    people = [dict(score_person(records, i)) for i in range(len(records))]
    rows = []
    for budget, method, n in people[0]:
        scores = np.array([person[budget, method, n] for person in people])
        baseline = np.array([person[budget, "population", 0] for person in people])
        delta = scores - baseline
        rows.append(
            dict(
                sequences=budget,
                method=method,
                setup_selections=n,
                stimulus_seconds=30 * n,
                correct=int(scores.sum()),
                attempts=20 * len(scores),
                accuracy=scores.mean() / 20,
                gain=delta.mean() / 20,
                improved=int((delta > 0).sum()),
                tied=int((delta == 0).sum()),
                worse=int((delta < 0).sum()),
                min_change=int(delta.min()),
                max_change=int(delta.max()),
            )
        )
    return pd.DataFrame(rows).sort_values(["sequences", "setup_selections", "method"])
