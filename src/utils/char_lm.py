"""Character n-gram language model (pure Python, no KenLM) for "smart spelling correction".

What it is
    A language model (LM) gives the probability of the next letter given the letters before
    it, learned from a list of texts. E.g. after "priy" the letter "a" is very likely. The
    recogniser only looks at the hands; the LM knows which letter sequences look like
    Indian names and places. Combining both fixes some misspellings ("pragman" -> "pragyan").

    order n = 5: the next letter depends on the 4 letters before it. "<" pads the start,
    ">" is the end of the text (so the LM can also say "a name usually ends here").

Smoothing: interpolated Witten-Bell
    An unseen 5-letter sequence must not get probability 0. Witten-Bell mixes the 5-gram
    estimate with the 4-gram, 3-gram, ... down to "every symbol equally likely":
        P(c | h) = (C(h c) + T(h) * P(c | shorter h)) / (C(h) + T(h))
    C = (weighted) count, T(h) = number of DIFFERENT letters seen after h. A history that
    was followed by many different letters trusts the shorter history more.

Use in beam search ("shallow fusion", src/utils/metrics.beam_search_nbest):
    score(text) = log P_ctc(text | video) + alpha * log P_lm(text) + beta * len(text)
    alpha = how much to trust the LM, beta = a bonus per letter (an LM makes short texts
    look more likely; beta compensates). Both are tuned on ISL-FS VALIDATION only.

Build: python -m tools.build_char_lm   (sources and counts: data/lm/SOURCES.md)
"""
import json
import math
from collections import defaultdict
from pathlib import Path

BOS, EOS = "<", ">"
ALPHABET = " abcdefghijklmnopqrstuvwxyz"          # what clean_text keeps
VOCAB = ALPHABET + EOS                             # symbols the LM predicts (28)


class CharNgramLM:
    def __init__(self, order: int = 5):
        assert order >= 1
        self.order = order
        # counts[h][c]: weighted count of letter c after history h (len(h) = 0 .. order-1)
        self.counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._cache: dict[tuple[str, str], float] = {}

    # ------------------------------------------------------------------ training
    def fit(self, texts, weight: float = 1.0) -> "CharNgramLM":
        """Add texts (already cleaned: a-z and space). Can be called several times, e.g.
        with a different weight per source."""
        for t in texts:
            if not t:
                continue
            assert set(t) <= set(ALPHABET), f"not cleaned: {t!r}"
            padded = BOS * (self.order - 1) + t + EOS
            for i in range(self.order - 1, len(padded)):
                c = padded[i]
                for k in range(self.order):                      # histories of length 0..n-1
                    self.counts[padded[i - k:i]][c] += weight
        self._cache.clear()
        return self

    # ------------------------------------------------------------------ scoring
    def logp(self, history: str, c: str) -> float:
        """Natural-log probability of symbol c (a letter, space or EOS) after `history`
        (the text so far, without padding)."""
        h = (BOS * (self.order - 1) + history)[-(self.order - 1):] if self.order > 1 else ""
        key = (h, c)
        if key not in self._cache:
            self._cache[key] = math.log(self._prob(h, c))
        return self._cache[key]

    def _prob(self, h: str, c: str) -> float:
        p = 1.0 / len(VOCAB)                                     # order 0: uniform
        for k in range(0, len(h) + 1):                           # short -> long history
            hk = h[len(h) - k:] if k else ""
            nxt = self.counts.get(hk)
            if not nxt:
                break                                            # longer histories unseen too
            total, types = sum(nxt.values()), len(nxt)
            p = (nxt.get(c, 0.0) + types * p) / (total + types)
        return p

    def score(self, text: str, eos: bool = True) -> float:
        """log P(text) (+ end of text)."""
        s = sum(self.logp(text[:i], ch) for i, ch in enumerate(text))
        return s + (self.logp(text, EOS) if eos else 0.0)

    def perplexity(self, texts) -> float:
        """Per-symbol perplexity (lower = the texts look more like the training texts)."""
        total, n = 0.0, 0
        for t in texts:
            total += self.score(t)
            n += len(t) + 1
        return math.exp(-total / max(n, 1))

    # ------------------------------------------------------------------ files
    def save(self, path, meta: dict | None = None) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"order": self.order, "meta": meta or {},
                   "counts": {h: dict(v) for h, v in self.counts.items()}},
                  open(path, "w"))

    @classmethod
    def load(cls, path) -> "CharNgramLM":
        d = json.load(open(path))
        lm = cls(d["order"])
        for h, v in d["counts"].items():
            lm.counts[h] = defaultdict(float, v)
        lm.meta = d.get("meta", {})
        return lm
