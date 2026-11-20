"""P300 speller paradigm: 6x6 matrix, stimulus sequence, character decoding."""

from .speller import (
    MATRIX,
    CHARS,
    char_to_codes,
    codes_to_char,
    decode_from_code_scores,
    score_vector_for_char,
)
from .sequence import make_sequence

__all__ = [
    "MATRIX",
    "CHARS",
    "char_to_codes",
    "codes_to_char",
    "decode_from_code_scores",
    "score_vector_for_char",
    "make_sequence",
]
