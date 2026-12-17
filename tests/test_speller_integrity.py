import pytest

from communicator.backend.bds_llm import load_aac_corpora, matrix_text


def test_no_corrupt_text():
    for bad in ("50MG", "A.1", "ß", "", "A\nB"):
        with pytest.raises(ValueError):
            matrix_text(bad)
    assert matrix_text("a b") == "A_B"


def test_every_prompt_is_spellable():
    for key, sentences in load_aac_corpora().items():
        if key.startswith("suite_"):
            assert all(matrix_text(s).replace("_", " ") == s for s in sentences)


def test_policy_bounds():
    from communicator.backend.bds_llm import FusionPolicy

    for bad in [
        dict(max_sequences=0),
        dict(lm_alpha_max=-1),
        dict(temperature=float("nan")),
        dict(stop_threshold=1.1),
    ]:
        with pytest.raises(ValueError):
            FusionPolicy("bad", **bad)
