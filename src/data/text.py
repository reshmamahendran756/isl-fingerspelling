"""Text cleaning and the character vocabulary, shared by all code.

Decision (2026-12-14): keep only lowercase a-z and space; remove everything else
(digits, '.', '-', brackets). Several spaces become one; spaces at the ends are removed.
"""
import re

VOCAB = list(" abcdefghijklmnopqrstuvwxyz")      # 27 characters; CTC blank is added by the model


def clean_text(text: str) -> str:
    """'Nur-Sultan (2019)' -> 'nursultan'. Lowercase, keep a-z and space only."""
    text = re.sub(r"[^a-z ]", "", str(text).lower())
    return re.sub(r" +", " ", text).strip()


def has_digit(text: str) -> bool:
    """True if the raw text contains a number (e.g. 'article 370').

    Decision (2026-12-14): these segments are DROPPED from every split, because the
    numbers are probably signed in the video but our vocabulary has no digits, so
    removing them from the label would make the label wrong.
    """
    return bool(re.search(r"\d", str(text)))


# ---------------------------------------------------------------- vocabulary
# id 0 = CTC blank ("no new letter in this frame"), then space and a-z.
BLANK = 0
ID_TO_CHAR = ["<blank>"] + VOCAB                     # 28 entries
CHAR_TO_ID = {c: i for i, c in enumerate(ID_TO_CHAR) if i != BLANK}
NUM_CLASSES = len(ID_TO_CHAR)                        # 28


def encode(text: str) -> list[int]:
    """Clean text -> list of class ids (no blanks). 'ab c' -> [2, 3, 1, 4]"""
    return [CHAR_TO_ID[c] for c in clean_text(text)]


def decode(ids) -> str:
    """List of class ids -> text (blanks are skipped)."""
    return "".join(ID_TO_CHAR[i] for i in ids if i != BLANK)


def ctc_min_frames(ids) -> int:
    """Fewest frames CTC needs for this label: one per symbol, plus one blank between
    two equal neighbours (e.g. 'll' needs l, blank, l)."""
    return len(ids) + sum(1 for a, b in zip(ids, ids[1:]) if a == b)
