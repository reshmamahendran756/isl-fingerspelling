"""B2: "Did you mean...?" for recognised names (edit distance to a list of common names).

data/names.txt: common Indian names, surnames, cities, states (written by hand, NOT from the
ISL-FS transcripts). Only a suggestion: the signer/clerk must tap to accept it, and it is
never used in any reported CER.
"""
from pathlib import Path

from src.utils.metrics import edit_distance


def load_names(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [l.strip().lower() for l in path.read_text().splitlines() if l.strip() and not l.startswith("#")]


def max_dist(word: str) -> int:
    """How many letter mistakes we allow: 1 for short words, 2 up to 10 letters, else 3."""
    return 1 if len(word) <= 5 else 2 if len(word) <= 10 else 3


def best_match(word: str, names: list[str]) -> tuple[str, int] | None:
    """Closest name within max_dist(word) letters (ties: the first in the list)."""
    best = None
    for n in names:
        if abs(len(n) - len(word)) > max_dist(word):
            continue
        d = edit_distance(n, word)
        if best is None or d < best[1]:
            best = (n, d)
    return best if best and best[1] <= max_dist(word) else None


def suggest(text: str, names: list[str]) -> dict | None:
    """Suggestion for the whole text (if it matches a multi-word entry) or word by word.
    None if the text is already a known name or nothing is close."""
    text = " ".join(text.lower().split())
    if not text or text in names:
        return None
    whole = best_match(text, names)
    if whole and whole[1] > 0:
        return {"suggestion": whole[0], "distance": whole[1]}
    words, changed, dist = [], False, 0
    for w in text.split():
        m = best_match(w, names) if w not in names else (w, 0)
        if m and m[1] > 0:
            words.append(m[0]); changed = True; dist += m[1]
        else:
            words.append(w)
    return {"suggestion": " ".join(words), "distance": dist} if changed else None
