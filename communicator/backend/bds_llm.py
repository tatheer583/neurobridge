"""Bayesian Dynamic Stopping (BDS), Character LM Prior Engine & Closed-Loop AAC Simulator.

Implements:
1. Fast local character-level interpolated n-gram language model (with clean interface
   for swapping in a local HuggingFace causal LLM) for sub-millisecond per-flash fusion.
2. Bayesian Dynamic Stopping (Ahmadi, Desain, & Thielen, 2024 risk-criterion inspired)
   using sequential calibrated EEG log-likelihood accumulation over a 6x6 P300 matrix.
3. Reliability-weighted bounded LM fusion preserving User Agency on high-perplexity OOV
   strings (EXP-02 Suite A vs. Suite B).
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import logsumexp

from eeg.data.registry import METADATA_DIR
from models.evaluation.metrics import dal_seno_utility, wolpaw_itr

# Standard 6x6 OpenBMI / BNCI P300 Speller Matrix (36 symbols)
SPELLER_ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ123456789_")
SPELLER_INDEX = {ch: idx for idx, ch in enumerate(SPELLER_ALPHABET)}
MATRIX_ROWS = 6
MATRIX_COLS = 6

# Compact built-in AAC English training text for fast zero-latency n-gram character prior
_AAC_PRIOR_CORPUS = [
    "PLEASE ADJUST MY PILLOW THANK YOU",
    "I NEED WATER NOW PLEASE HELP ME",
    "CALL THE NURSE OR DOCTOR RIGHT NOW",
    "TURN OFF THE LIGHT PLEASE IT IS TOO BRIGHT",
    "TURN ON THE LIGHT PLEASE",
    "I AM FEELING TIRED TODAY I WANT TO REST",
    "PLEASE OPEN THE WINDOW I NEED FRESH AIR",
    "PLEASE CLOSE THE DOOR THANK YOU",
    "CAN WE TALK FOR A MINUTE PLEASE",
    "MY NECK HURTS A LITTLE CAN YOU MOVE MY HEAD",
    "I AM HUNGRY CAN I HAVE SOME FOOD OR TEA",
    "I AM COLD PLEASE GIVE ME A BLANKET",
    "I AM HOT PLEASE TURN ON THE FAN",
    "THANK YOU FOR YOUR HELP AND PATIENCE",
    "GOOD MORNING HOW ARE YOU DOING TODAY",
    "GOOD NIGHT SLEEP WELL SEE YOU TOMORROW",
    "YES PLEASE THAT IS MUCH BETTER NOW",
    "NO THANK YOU I AM OKAY FOR NOW",
    "PLEASE CHECK MY BREATHING TUBE AND MASK",
    "NEURAL NETWORKS AND DEEP LEARNING SYSTEMS",
    "BRAIN COMPUTER INTERFACE FOR ASSISTIVE COMMUNICATION",
    "HELLO MY NAME IS PLEASE CALL MY FAMILY",
    "WHAT TIME IS IT RIGHT NOW",
    "PLEASE PLAY SOME MUSIC OR TURN ON THE RADIO",
    "I LOVE YOU ALL VERY MUCH THANK YOU",
    "WAIT A SECOND I WANT TO SAY SOMETHING ELSE",
    "PLEASE READ THAT MESSAGE AGAIN SLOWLY",
]


def matrix_text(text: str) -> str:
    """Only ASCII case and literal space may change. Zero is absent from this board."""
    normalized = text.upper().replace(" ", "_")
    if not text or not text.isascii() or any(c not in SPELLER_INDEX for c in normalized):
        raise ValueError("Use A-Z, 1-9 and space or underscore on the 6 by 6 board")
    return normalized


def levenshtein_distance(a: str, b: str) -> int:
    """Exact Levenshtein character edit distance for Character Error Rate (CER)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


class CharacterLanguageModel:
    """Fast interpolated 4-gram character language model over the 36-symbol speller alphabet.

    Runs in <0.1 ms per character update (strictly respecting the <100 ms real-time budget).
    """

    def __init__(
        self,
        alphabet: list[str] | None = None,
        extra_sentences: list[str] | None = None,
        smoothing: float = 0.25,
    ) -> None:
        self.alphabet = alphabet or list(SPELLER_ALPHABET)
        self.smoothing = float(smoothing)
        if not 0 < self.smoothing < np.inf:
            raise ValueError("Expected finite positive smoothing")
        self.unigram: Counter[str] = Counter()
        self.bigram: dict[str, Counter[str]] = defaultdict(Counter)
        self.trigram: dict[str, Counter[str]] = defaultdict(Counter)
        self.fourgram: dict[str, Counter[str]] = defaultdict(Counter)

        corpus = list(_AAC_PRIOR_CORPUS)
        if extra_sentences:
            corpus.extend(extra_sentences)
        self._fit(corpus)

    def _normalize(self, text: str) -> str:
        text = text.upper().replace(" ", "_")
        return "".join(ch for ch in text if ch in self.alphabet)

    def _fit(self, sentences: list[str]) -> None:
        for raw in sentences:
            s = "___" + self._normalize(raw) + "_"
            for i in range(3, len(s)):
                ch = s[i]
                self.unigram[ch] += 1
                self.bigram[s[i - 1]][ch] += 1
                self.trigram[s[i - 2 : i]][ch] += 1
                self.fourgram[s[i - 3 : i]][ch] += 1

    def next_char_log_probs(self, history: str) -> np.ndarray:
        """Return log P_LM(c | history) over the 36-symbol speller alphabet."""
        norm = "___" + self._normalize(history)
        c1 = norm[-1]
        c2 = norm[-2:]
        c3 = norm[-3:]

        v = float(len(self.alphabet))
        uni_total = float(sum(self.unigram.values())) + self.smoothing * v
        bi_counts = self.bigram.get(c1, Counter())
        bi_total = float(sum(bi_counts.values()))
        tri_counts = self.trigram.get(c2, Counter())
        tri_total = float(sum(tri_counts.values()))
        four_counts = self.fourgram.get(c3, Counter())
        four_total = float(sum(four_counts.values()))

        probs = np.zeros(len(self.alphabet), dtype=np.float64)
        for idx, ch in enumerate(self.alphabet):
            p1 = (self.unigram[ch] + self.smoothing) / uni_total
            p2 = (bi_counts[ch] + self.smoothing * p1 * v) / (bi_total + self.smoothing * v)
            p3 = (tri_counts[ch] + self.smoothing * p2 * v) / (tri_total + self.smoothing * v)
            p4 = (four_counts[ch] + self.smoothing * p3 * v) / (four_total + self.smoothing * v)
            probs[idx] = 0.08 * p1 + 0.17 * p2 + 0.30 * p3 + 0.45 * p4

        probs = np.clip(probs, 1e-9, 1.0)
        probs /= probs.sum()
        return np.log(probs)


@dataclass
class FusionPolicy:
    """Configuration for stopping and EEG+LM fusion."""

    name: str
    dynamic_stopping: bool = True
    max_sequences: int = 5
    stop_threshold: float = 0.85
    risk_ratio: float = 0.15  # Bayesian cost ratio (time cost vs error cost)
    use_lm: bool = False
    lm_alpha_max: float = 0.0
    lm_decay_per_seq: float = 0.0  # Decay LM prior as EEG sequences accumulate
    temperature: float = 1.0  # Online/validation calibration temperature

    def __post_init__(self):
        if type(self.max_sequences) is not int or not 1 <= self.max_sequences <= 100:
            raise ValueError("Invalid sequence budget")
        if not 0 < self.stop_threshold <= 1 or not 0 <= self.risk_ratio <= 1:
            raise ValueError("Invalid stopping probabilities")
        if not 0 <= self.lm_alpha_max <= 10 or not 0 <= self.lm_decay_per_seq <= 1:
            raise ValueError("Invalid language weight or decay")
        if not 0.1 <= self.temperature <= 100:
            raise ValueError("Invalid temperature")


def simulate_speller_trial(
    intended_char: str,
    history: str,
    target_logits_pool: np.ndarray,
    nontarget_logits_pool: np.ndarray,
    policy: FusionPolicy,
    lm: CharacterLanguageModel,
    rng: np.random.Generator,
    soa_s: float = 0.175,
    pause_s: float = 1.5,
    trace: list[dict] | None = None,
) -> dict[str, Any]:
    """Simulate one 6x6 P300 character selection with real subject EEG flash logits."""
    for pool in (target_logits_pool, nontarget_logits_pool):
        if pool.ndim != 2 or not len(pool) or pool.shape[1] != 2 or not np.isfinite(pool).all():
            raise ValueError("Expected nonempty finite binary logits")
    if not 0 < soa_s < np.inf or not 0 <= pause_s < np.inf or lm.alphabet != SPELLER_ALPHABET:
        raise ValueError("Invalid timing or language model alphabet")
    t0 = time.perf_counter()
    intended_char = matrix_text(intended_char)
    if len(intended_char) != 1:
        raise ValueError("Expected a single target")
    target_idx = SPELLER_INDEX[intended_char]
    target_row = target_idx // MATRIX_COLS
    target_col = target_idx % MATRIX_COLS

    n_symbols = len(SPELLER_ALPHABET)
    # Precompute log P_LM(c | history)
    lm_log_p = lm.next_char_log_probs(history) if policy.use_lm else np.full(n_symbols, -math.log(n_symbols))
    eeg_ll = np.zeros(n_symbols, dtype=np.float64)

    # Precompute row/col membership masks
    row_masks = [
        np.array([i // MATRIX_COLS == r for i in range(n_symbols)], dtype=bool) for r in range(MATRIX_ROWS)
    ]
    col_masks = [
        np.array([i % MATRIX_COLS == c for i in range(n_symbols)], dtype=bool) for c in range(MATRIX_COLS)
    ]

    # Sample scaled log-likelihood ratios (LLR = log P(T|e) - log P(NT|e)) from real subject flashes
    tau = max(policy.temperature, 0.1)
    n_t_pool = len(target_logits_pool)
    n_nt_pool = len(nontarget_logits_pool)

    selected_idx = 0
    eeg_only_idx = 0
    seq_used = policy.max_sequences
    final_probs = np.full(n_symbols, 1.0 / n_symbols)

    for seq in range(1, policy.max_sequences + 1):
        # 6 row flashes + 6 column flashes per sequence
        for r in range(MATRIX_ROWS):
            if r == target_row:
                raw_logit = target_logits_pool[rng.integers(0, n_t_pool)]
            else:
                raw_logit = nontarget_logits_pool[rng.integers(0, n_nt_pool)]
            llr = (float(raw_logit[1]) - float(raw_logit[0])) / tau
            eeg_ll[row_masks[r]] += llr

        for c in range(MATRIX_COLS):
            if c == target_col:
                raw_logit = target_logits_pool[rng.integers(0, n_t_pool)]
            else:
                raw_logit = nontarget_logits_pool[rng.integers(0, n_nt_pool)]
            llr = (float(raw_logit[1]) - float(raw_logit[0])) / tau
            eeg_ll[col_masks[c]] += llr

        # Bounded, repetition-decayed LM mixing weight alpha_t so repeated EEG overrides LM bias
        if policy.use_lm:
            alpha_t = max(0.0, policy.lm_alpha_max * (1.0 - policy.lm_decay_per_seq * (seq - 1)))
        else:
            alpha_t = 0.0

        log_post = eeg_ll + alpha_t * lm_log_p
        log_post -= logsumexp(log_post)
        probs = np.exp(log_post)

        max_p = float(np.max(probs))
        selected_idx = int(np.argmax(probs))
        eeg_only_idx = int(np.argmax(eeg_ll))
        final_probs = probs
        seq_used = seq

        if trace is not None:
            trace.append(
                dict(
                    repetition_k=seq,
                    all_posteriors=probs.tolist(),
                    lm_prior_weight_alpha=alpha_t,
                    decoder_temperature_tau=tau,
                    highlight_row=target_row,
                    highlight_col=target_col,
                )
            )
        if policy.dynamic_stopping and seq < policy.max_sequences:
            # Bayesian risk-criterion early stopping: expected error risk < threshold
            expected_err_risk = 1.0 - max_p
            # Apply both configured criteria at every repetition
            dynamic_err_bound = min(1.0 - policy.stop_threshold, policy.risk_ratio)
            if expected_err_risk <= dynamic_err_bound:
                break

    elapsed_compute_ms = (time.perf_counter() - t0) * 1000.0
    trial_time_s = seq_used * 12 * soa_s + pause_s
    emitted_char = SPELLER_ALPHABET[selected_idx]
    eeg_char = SPELLER_ALPHABET[eeg_only_idx]

    return {
        "intended": intended_char,
        "emitted": emitted_char,
        "eeg_only_argmax": eeg_char,
        "correct": emitted_char == intended_char,
        "eeg_correct": eeg_char == intended_char,
        "overcorrected": (eeg_char == intended_char) and (emitted_char != intended_char),
        "rescued_by_lm": (eeg_char != intended_char) and (emitted_char == intended_char),
        "sequences_used": seq_used,
        "trial_time_s": trial_time_s,
        "threshold_met": bool(
            1 - float(np.max(final_probs)) <= min(1 - policy.stop_threshold, policy.risk_ratio)
        ),
        "max_posterior": float(np.max(final_probs)),
        "compute_ms": elapsed_compute_ms,
    }


def evaluate_communicator_suite(
    target_logits: np.ndarray,
    nontarget_logits: np.ndarray,
    sentences: list[str],
    policy: FusionPolicy,
    lm: CharacterLanguageModel,
    seed: int = 42,
) -> dict[str, float | None]:
    """Run closed-loop character-by-character speller replay over an entire sentence suite."""
    if not sentences:
        raise ValueError("Expected one or more prompts")
    exact = digits = digit_errors = 0
    total_chars = 0
    correct_chars = 0
    eeg_correct = 0
    overcorrections = 0
    rescues = 0
    total_sequences = 0
    total_time_s = 0.0
    total_edit_dist = 0
    compute_ms_list: list[float] = []

    for sentence_id, sent in enumerate(sentences):
        norm = matrix_text(sent)
        typed_history = ""
        for position, ch in enumerate(norm):
            rng = np.random.default_rng([seed, sentence_id, position])
            res = simulate_speller_trial(
                intended_char=ch,
                history=typed_history,
                target_logits_pool=target_logits,
                nontarget_logits_pool=nontarget_logits,
                policy=policy,
                lm=lm,
                rng=rng,
            )
            if ch.isdigit():
                digits += 1
                digit_errors += int(not res["correct"])
            total_chars += 1
            correct_chars += int(res["correct"])
            eeg_correct += int(res["eeg_correct"])
            overcorrections += int(res["overcorrected"])
            rescues += int(res["rescued_by_lm"])
            total_sequences += int(res["sequences_used"])
            total_time_s += float(res["trial_time_s"])
            compute_ms_list.append(float(res["compute_ms"]))
            typed_history += res["emitted"]
        exact += int(typed_history == norm)
        total_edit_dist += levenshtein_distance(typed_history, norm)

    acc = correct_chars / max(total_chars, 1)
    cer = total_edit_dist / max(total_chars, 1)
    mean_seq = total_sequences / max(total_chars, 1)
    mean_trial_s = total_time_s / max(total_chars, 1)
    # Realistic net CPM/WPM accounting for backspace correction cycles (net rate = max(0, 2p-1))
    net_cpm = max(0.0, (2.0 * acc - 1.0) * (60.0 / max(mean_trial_s, 1e-6)))
    net_wpm = net_cpm / 5.0
    backspace_ratio = (1.0 - acc) / max(acc, 1e-6) if acc > 0.0 else 1.0

    return {
        "exact_message_rate": exact / len(sentences),
        "digits": digits,
        "digit_error_rate": digit_errors / digits if digits else None,
        "characters": total_chars,
        "eeg_correct_at_stop": eeg_correct,
        "overcorrections": overcorrections,
        "rescues": rescues,
        "loss_given_eeg_correct": overcorrections / eeg_correct if eeg_correct else None,
        "rescue_given_eeg_wrong": rescues / (total_chars - eeg_correct)
        if eeg_correct < total_chars
        else None,
        "char_accuracy": float(acc),
        "cer": float(cer),
        "overcorrection_rate": float(overcorrections / max(total_chars, 1)),
        "lm_rescue_rate": float(rescues / max(total_chars, 1)),
        "mean_sequences": float(mean_seq),
        "mean_trial_s": float(mean_trial_s),
        "wolpaw_itr_bpm": wolpaw_itr(len(SPELLER_ALPHABET), acc, mean_trial_s),
        "dal_seno_utility_bpm": dal_seno_utility(len(SPELLER_ALPHABET), acc, mean_trial_s),
        "effective_wpm": float(net_wpm),
        "backspace_ratio": float(min(backspace_ratio, 5.0)),
        "fusion_p95_ms": float(np.percentile(compute_ms_list, 95)) if compute_ms_list else 0.0,
    }


def load_aac_corpora() -> dict[str, Any]:
    """Load Suite A (In-Distribution AAC) and Suite B (OOV Agency Stress Test) corpora."""
    path = METADATA_DIR / "aac_corpora.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["schema_version"] != "2.0" or list(data["alphabet"]) != SPELLER_ALPHABET:
        raise ValueError("Unexpected text suite version or alphabet")
    for key in ("suite_a_in_distribution_aac", "suite_b_oov_agency_stress"):
        if not data[key] or len(set(data[key])) != len(data[key]):
            raise ValueError("Empty or repeated prompts")
        for prompt in data[key]:
            matrix_text(prompt)
    return data
