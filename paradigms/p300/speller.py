"""The 6x6 P300 speller matrix and row/column decoding logic.

Stimulus code convention (BCI Competition III / BCI2000):
    1..6  -> columns, left to right
    7..12 -> rows, top to bottom
A character is the intersection of its flashed column and row.
"""

from __future__ import annotations

import numpy as np

ROWS = [
    "ABCDEF",
    "GHIJKL",
    "MNOPQR",
    "STUVWX",
    "YZ1234",
    "56789_",
]
MATRIX = np.array([list(r) for r in ROWS])
CHARS = list("".join(ROWS))


def char_to_codes(char):
    """Return ``(col_code, row_code)`` for a character."""
    pos = np.argwhere(MATRIX == char)
    if len(pos) == 0:
        raise ValueError(f"character {char!r} is not in the speller matrix")
    row, col = int(pos[0][0]), int(pos[0][1])
    return col + 1, row + 7


def codes_to_char(col_code, row_code):
    """Return the character at the intersection of a column and row code."""
    col = int(col_code) - 1
    row = int(row_code) - 7
    if not (0 <= row < 6 and 0 <= col < 6):
        raise ValueError(f"invalid codes: col={col_code}, row={row_code}")
    return str(MATRIX[row, col])


def score_vector_for_char(scores, codes, mask):
    """Mean target score per stimulus code for the stimuli selected by ``mask``.

    Returns a length-12 array indexed ``[code - 1]``.
    """
    scores = np.asarray(scores, dtype=float)
    codes = np.asarray(codes, dtype=int)
    mask = np.asarray(mask, dtype=bool)
    out = np.zeros(12, dtype=float)
    for code in range(1, 13):
        sel = mask & (codes == code)
        if sel.any():
            out[code - 1] = scores[sel].mean()
    return out


def decode_from_code_scores(code_scores):
    """Decode one character from a length-12 score vector.

    ``code_scores`` is indexed ``[code - 1]`` (code 1..12). The best column among
    codes 1..6 and best row among codes 7..12 define the character.
    """
    code_scores = np.asarray(code_scores, dtype=float).ravel()
    if code_scores.size != 12:
        raise ValueError("code_scores must have length 12")
    col_code = 1 + int(np.argmax(code_scores[0:6]))
    row_code = 7 + int(np.argmax(code_scores[6:12]))
    return codes_to_char(col_code, row_code)
