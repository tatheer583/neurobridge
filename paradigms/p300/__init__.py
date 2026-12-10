"""P300 speller paradigm: 6x6 matrix, stimulus sequence, character decoding."""

from .sequence import make_sequence
from .speller import (
    CHARS,
    MATRIX,
    char_to_codes,
    codes_to_char,
    decode_from_code_scores,
    score_vector_for_char,
)

__all__ = [
    "MATRIX",
    "CHARS",
    "char_to_codes",
    "codes_to_char",
    "decode_from_code_scores",
    "score_vector_for_char",
    "make_sequence",
]
