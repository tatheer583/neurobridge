"""Offline evaluation on complete recorded sequences, independent of text priors."""


def folds(n: int):
    if n < 3:
        raise ValueError("At least three people required")
    for test in range(n):
        val = (test + 1) % n
        yield [i for i in range(n) if i not in (test, val)], val, test
