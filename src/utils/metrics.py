"""Character Error Rate (CER) and CTC decoding (greedy + beam search).

CER = (S + D + I) / N
  S = substituted characters, D = deleted, I = inserted, N = characters in the reference.
  (S + D + I) is the edit (Levenshtein) distance: the fewest single-character changes that
  turn the prediction into the reference. Spaces count as characters.
  Over a whole test set we add up all edits and all reference characters, then divide
  (so long words count more, the same as HandReader / OpenFS and jiwer).
Letter accuracy = 1 - CER (can be negative if the model inserts many extra letters).

CTC decoding: the model gives, for every frame, a probability for each symbol
(blank, space, a-z).
  * greedy: take the most likely symbol in each frame, merge repeats, drop blanks.
      e.g. frames  a a _ a b b  ->  a _ a b  ->  "aab"   (_ = blank)
  * beam search ("prefix beam search"): keep the `beam_width` most likely partial texts
    while walking through the frames. A text can be produced by many frame paths
    (e.g. "a" from "a_", "_a", "aa"); beam search adds their probabilities up, which
    greedy cannot. It is slower but usually equal or better.
"""
from collections import defaultdict

import numpy as np

from src.data.text import BLANK, ID_TO_CHAR
from src.utils.char_lm import EOS

NEG_INF = -np.inf


# ---------------------------------------------------------------- CER
def edit_distance(ref: str, hyp: str) -> int:
    """Levenshtein distance (substitutions + deletions + insertions) between two strings."""
    prev = list(range(len(hyp) + 1))               # distance from "" to hyp[:j]
    for i, r in enumerate(ref, start=1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            cur[j] = min(prev[j] + 1,              # delete r
                         cur[j - 1] + 1,           # insert h
                         prev[j - 1] + (r != h))   # substitute (free if equal)
        prev = cur
    return prev[-1]


def cer(refs, hyps) -> float:
    """Corpus CER: total edits / total reference characters.
    Accepts single strings or lists of strings."""
    if isinstance(refs, str):
        refs, hyps = [refs], [hyps]
    assert len(refs) == len(hyps), "need one prediction per reference"
    n_chars = sum(len(r) for r in refs)
    if n_chars == 0:
        raise ValueError("references are empty: CER is undefined")
    return sum(edit_distance(r, h) for r, h in zip(refs, hyps)) / n_chars


def letter_accuracy(refs, hyps) -> float:
    """1 - CER."""
    return 1.0 - cer(refs, hyps)


# ------------------------------------------------------------ decoding
def greedy_decode(log_probs: np.ndarray, blank: int = BLANK) -> list[int]:
    """(T, C) per-frame (log-)probabilities -> list of class ids."""
    best = np.asarray(log_probs).argmax(axis=-1)
    out, prev = [], None
    for c in best:
        if c != prev and c != blank:
            out.append(int(c))
        prev = c
    return out


def beam_search_decode(log_probs: np.ndarray, beam_width: int = 10, blank: int = BLANK,
                       top_k: int | None = None, lm=None, alpha: float = 0.0,
                       beta: float = 0.0) -> list[int]:
    """CTC prefix beam search on (T, C) log-probabilities. Returns the best class ids.
    (The search itself is in beam_search_nbest; this keeps only the best result.)"""
    return beam_search_nbest(log_probs, beam_width, 1, blank, top_k, lm, alpha, beta)[0][0]


def beam_search_nbest(log_probs: np.ndarray, beam_width: int = 10, n: int = 10,
                      blank: int = BLANK, top_k: int | None = None, lm=None,
                      alpha: float = 0.0, beta: float = 0.0) -> list[tuple[list[int], float]]:
    """CTC prefix beam search; returns the n best [(class ids, score), ...], best first.
    Without an LM the score is the CTC log-probability of the text. Used by
    beam_search_decode (n=1) and by the demo's vocabulary mode (which compares the n best
    guesses with a word list).

    Optional character LM ("shallow fusion", src/utils/char_lm.py): beams are ranked by
        log P_ctc + alpha * log P_lm(text) + beta * len(text)
    and at the end the LM's "text ends here" probability is added (alpha * log P_lm(end)).
    lm=None or alpha=beta=0 gives exactly the plain beam search.

    For every kept prefix we track two log-probabilities:
      pb  = all paths that produce this prefix and END IN A BLANK
      pnb = all paths that produce this prefix and end in its last character
    We need both because a repeated character only counts twice if a blank separates
    the two ("l l" = "l", but "l _ l" = "ll").
    top_k: only try the k most likely symbols in each frame (faster; None = all).
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    beams = {(): (0.0, NEG_INF)}                       # empty text, probability 1 (log 0)
    use_lm = lm is not None and (alpha != 0.0 or beta != 0.0)
    lm_score = {(): 0.0}                               # alpha*log P_lm(prefix) + beta*len

    def fused(prefix, pb_pnb):
        """Ranking score of a beam (just the CTC probability without an LM)."""
        s = np.logaddexp(*pb_pnb)
        if use_lm:
            if prefix not in lm_score:                 # one new letter after its parent
                parent, text = prefix[:-1], "".join(ID_TO_CHAR[i] for i in prefix[:-1])
                lm_score[prefix] = (lm_score[parent] + beta
                                    + alpha * lm.logp(text, ID_TO_CHAR[prefix[-1]]))
            s += lm_score[prefix]
        return s
    for t in range(lp.shape[0]):
        frame = lp[t]
        symbols = range(len(frame)) if top_k is None else np.argsort(frame)[-top_k:]
        nxt = defaultdict(lambda: [NEG_INF, NEG_INF])
        for prefix, (pb, pnb) in beams.items():
            total = np.logaddexp(pb, pnb)
            for c in symbols:
                p = frame[c]
                if c == blank:                         # blank: text stays the same
                    nxt[prefix][0] = np.logaddexp(nxt[prefix][0], total + p)
                    continue
                new = prefix + (int(c),)
                if prefix and c == prefix[-1]:
                    # same char again: only extends the text after a blank ...
                    nxt[new][1] = np.logaddexp(nxt[new][1], pb + p)
                    # ... otherwise it just continues the same character
                    nxt[prefix][1] = np.logaddexp(nxt[prefix][1], pnb + p)
                else:
                    nxt[new][1] = np.logaddexp(nxt[new][1], total + p)
        beams = dict(sorted(nxt.items(), key=lambda kv: -fused(*kv))[:beam_width])

    def final(prefix, pb_pnb):
        s = fused(prefix, pb_pnb)
        if use_lm:                                     # the LM's "the text ends here"
            s += alpha * lm.logp("".join(ID_TO_CHAR[i] for i in prefix), EOS)
        return s
    ranked = sorted(((p, final(p, v)) for p, v in beams.items()), key=lambda ps: -ps[1])
    return [(list(prefix), float(score)) for prefix, score in ranked[:max(1, n)]]


def sequence_log_prob(log_probs: np.ndarray, beams_result: list[int], blank: int = BLANK) -> float:
    """Exact log-probability that CTC outputs this text (forward algorithm). Used in tests."""
    lp = np.asarray(log_probs, dtype=np.float64)
    ext = [blank]
    for c in beams_result:
        ext += [c, blank]                              # a _ b _ ... with blanks between
    S, T = len(ext), lp.shape[0]
    alpha = np.full(S, NEG_INF)
    alpha[0] = lp[0, ext[0]]
    if S > 1:
        alpha[1] = lp[0, ext[1]]
    for t in range(1, T):
        new = np.full(S, NEG_INF)
        for s in range(S):
            a = alpha[s]
            if s > 0:
                a = np.logaddexp(a, alpha[s - 1])
            if s > 1 and ext[s] != blank and ext[s] != ext[s - 2]:
                a = np.logaddexp(a, alpha[s - 2])
            new[s] = a + lp[t, ext[s]]
        alpha = new
    return float(np.logaddexp(alpha[-1], alpha[-2]) if S > 1 else alpha[-1])
