"""Unit tests for CER and CTC decoding.  Run:  python -m pytest tests -q"""
import itertools
import random

import jiwer
import numpy as np
import pytest

from src.data.text import clean_text
from src.utils.metrics import (beam_search_decode, cer, edit_distance, greedy_decode,
                               letter_accuracy, sequence_log_prob)


# ----------------------------------------------------------------- CER
@pytest.mark.parametrize("ref, hyp, expected", [
    ("abc", "abc", 0.0),          # perfect
    ("abc", "abd", 1 / 3),        # 1 substitution
    ("abc", "ab", 1 / 3),         # 1 deletion
    ("abc", "abcd", 1 / 3),       # 1 insertion
    ("abc", "", 1.0),             # everything deleted
    ("kitten", "sitting", 3 / 6), # classic: 2 substitutions + 1 insertion
    ("a b", "ab", 1 / 3),         # the space is a character
    ("ab", "abcdef", 4 / 2),      # CER can be above 1 (many insertions)
])
def test_cer_known_examples(ref, hyp, expected):
    assert cer(ref, hyp) == pytest.approx(expected)


def test_corpus_cer_adds_edits_and_characters():
    # 1 edit in 3 chars + 0 edits in 2 chars = 1/5 (not the mean of 1/3 and 0)
    assert cer(["abc", "de"], ["abd", "de"]) == pytest.approx(1 / 5)
    assert letter_accuracy(["abc", "de"], ["abd", "de"]) == pytest.approx(4 / 5)


def test_cer_matches_jiwer_on_random_strings():
    # jiwer strips spaces at both ends of each string before counting; our labels and
    # predictions are always in clean_text form (no leading/trailing/double spaces), so
    # we compare on strings in that same form.
    rng = random.Random(0)
    alphabet = "abcdefghij "
    for _ in range(200):
        refs = [clean_text("".join(rng.choices(alphabet, k=rng.randint(1, 12)))) or "a" for _ in range(3)]
        hyps = [clean_text("".join(rng.choices(alphabet, k=rng.randint(0, 12)))) for _ in range(3)]
        assert cer(refs, hyps) == pytest.approx(jiwer.cer(refs, hyps))


def test_cer_counts_every_space_unlike_jiwer():
    # Documented difference: ' ab' vs 'ab' is 1 edit for us (the space counts), 0 for jiwer.
    assert cer(" ab", "ab") == pytest.approx(1 / 3)
    assert jiwer.cer(" ab", "ab") == 0.0


def test_edit_distance_symmetric_and_empty():
    assert edit_distance("", "") == 0
    assert edit_distance("abc", "") == 3
    assert edit_distance("ab", "ba") == edit_distance("ba", "ab") == 2


def test_empty_reference_raises():
    with pytest.raises(ValueError):
        cer("", "a")


# -------------------------------------------------------------- decoding
def onehot_log_probs(path, n_classes=5):
    """Frames that are (almost) certain: path = class id per frame."""
    lp = np.full((len(path), n_classes), np.log(1e-6))
    for t, c in enumerate(path):
        lp[t, c] = np.log(1 - 1e-6 * (n_classes - 1))
    return lp


def test_greedy_merges_repeats_and_drops_blanks():
    assert greedy_decode(onehot_log_probs([2, 2, 0, 2, 3, 3])) == [2, 2, 3]   # a a _ a b b -> aab
    assert greedy_decode(onehot_log_probs([2, 2, 2])) == [2]                  # no blank -> one 'a'
    assert greedy_decode(onehot_log_probs([0, 0, 0])) == []


def test_beam_equals_greedy_on_certain_frames():
    path = [0, 3, 3, 0, 4, 0, 4, 1, 2]
    lp = onehot_log_probs(path)
    assert beam_search_decode(lp, beam_width=5) == greedy_decode(lp)


def test_beam_beats_greedy_classic_case():
    # 2 frames, P(blank)=0.6, P(a)=0.4 in both. Greedy: "_ _" -> "" (prob 0.36).
    # But "a" can come from "a_", "_a", "aa": 0.24 + 0.24 + 0.16 = 0.64 > 0.36.
    lp = np.log(np.array([[0.6, 0.0 + 1e-12, 0.4], [0.6, 1e-12, 0.4]]))
    assert greedy_decode(lp) == []
    assert beam_search_decode(lp, beam_width=4) == [2]
    assert np.exp(sequence_log_prob(lp, [2])) == pytest.approx(0.64, abs=1e-6)


def brute_force_best(lp, blank=0):
    """Try every frame path, add up the probability of each output text, return the best."""
    T, C = lp.shape
    totals = {}
    for path in itertools.product(range(C), repeat=T):
        out = tuple(greedy_decode(np.eye(C)[list(path)], blank))
        p = np.exp(sum(lp[t, c] for t, c in enumerate(path)))
        totals[out] = totals.get(out, 0.0) + p
    best = max(totals, key=totals.get)
    return list(best), totals


def test_beam_search_finds_exact_best_on_small_random_cases():
    rng = np.random.default_rng(0)
    for _ in range(30):
        logits = rng.normal(size=(4, 3)) * 2
        lp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
        best, totals = brute_force_best(lp)
        found = beam_search_decode(lp, beam_width=50)
        # same probability as the true best (ties are allowed to differ in text)
        assert totals[tuple(found)] == pytest.approx(totals[tuple(best)])
        # and the forward algorithm agrees with brute force
        assert np.exp(sequence_log_prob(lp, found)) == pytest.approx(totals[tuple(found)])
