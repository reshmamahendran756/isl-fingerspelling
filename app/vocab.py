"""Vocabulary mode (optional, for the demo): pick the closest word from a short word list.

The model spells freely, letter by letter. In vocabulary mode we also look at the beam
search's best guesses (candidates, most likely first) and choose the list word with the
smallest edit distance (letters to change, add or remove) to any of them. Ties go to the
more likely guess. Example: guesses ["bal", "bat"] and the list [bat, cat]: "bat" is
0 edits from the 2nd guess, so "bat" wins, even though "bal" was the top guess.

This is a DEMO aid, clearly labelled "Vocabulary mode" in the app: with a short list
the result will always be one of the listed words, so it is never reported as accuracy.
The list is kept in configs/demo_vocab.txt (one word or name per line, editable in the
app's settings panel).
"""
from pathlib import Path

from src.data.text import clean_text
from src.utils.metrics import edit_distance

MAX_WORDS = 500          # the settings panel refuses longer lists
MAX_LEN = 40             # characters per entry


def parse_vocab(text: str) -> list[str]:
    """One entry per line (commas also split). Lines starting with # are comments.
    Cleaned like the training text (lowercase a-z and space); empty lines, too-long
    entries and duplicates are dropped."""
    words, seen = [], set()
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    for line in "\n".join(lines).replace(",", "\n").splitlines():
        w = clean_text(line)
        if w and len(w) <= MAX_LEN and w not in seen:
            seen.add(w)
            words.append(w)
    return words[:MAX_WORDS]


def load_vocab(path: Path) -> list[str]:
    return parse_vocab(path.read_text()) if path.exists() else []


def save_vocab(path: Path, words: list[str]) -> None:
    header = "# Demo vocabulary (vocabulary mode): one word or name per line. Edited in the app's settings.\n"
    path.write_text(header + "\n".join(words) + "\n")


def match_vocab(candidates: list, vocab: list[str]) -> dict | None:
    """candidates: [(text, log-probability), ...] most likely first (Recognizer output).
    Returns {"word", "distance", "candidate", "rank"} for the closest list word, or None
    if the list or the candidates are empty."""
    best = None
    for rank, cand in enumerate(candidates):
        text = cand[0] if isinstance(cand, (list, tuple)) else cand
        for w in vocab:
            key = (edit_distance(w, text), rank)
            if best is None or key < best[0]:
                best = (key, w, text)
    if best is None:
        return None
    (dist, rank), word, text = best
    return {"word": word, "distance": dist, "candidate": text, "rank": rank}
