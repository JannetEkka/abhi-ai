"""Pull the gloss out of a model's raw reply, the same way for every system compared."""

from __future__ import annotations

ARROW = "→"


def extract_gloss(raw: str) -> str:
    """Return the gloss: the first non-empty line, and only what follows an arrow if it has one.

    Base models often echo the sentence and then write "sentence → GLOSS"; taking the
    part after the arrow gives them the most generous reading.
    """
    line = next((part.strip() for part in raw.splitlines() if part.strip()), "")
    if ARROW in line:
        after = line.rsplit(ARROW, 1)[1].strip()
        if after:
            return after
    return line
