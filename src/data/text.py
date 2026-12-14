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
