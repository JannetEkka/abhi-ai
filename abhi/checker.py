"""Plain-code checker for ISL gloss. The model writes gloss; this decides everything else.

Gloss format (what the model is trained to write):

* signs are English words in capitals, separated by spaces: ``TOMORROW DOCTOR YOU``;
* a sign for a phrase joins its words with hyphens: ``THANK-YOU``, ``NEXT-WEEK``;
* fingerspelling is single letters joined by hyphens: ``R-U-M-P-A``;
* numbers are digits: ``10``.

The checker gives each token a status (sign, number, fingerspell, unsignable)
and lists every broken grammar rule. It never invents a sign: a word with no
ISLRTC video is "unsignable" and the page shows it in red.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from abhi.dictionary import Dictionary, Sign, load

BANNED = frozenset({"IS", "AM", "ARE", "WAS", "WERE", "BE", "BEEN", "THE", "A", "AN"})
TIME_WORDS = frozenset(
    {
        "TODAY",
        "TOMORROW",
        "YESTERDAY",
        "NOW",
        "MORNING",
        "AFTERNOON",
        "EVENING",
        "NIGHT",
        "MONDAY",
        "TUESDAY",
        "WEDNESDAY",
        "THURSDAY",
        "FRIDAY",
        "SATURDAY",
        "SUNDAY",
        "NEXT-WEEK",
        "LAST-WEEK",
        "WEEK",
        "MONTH",
        "YEAR",
        "LAST-MONTH",
        "BEFORE",
        "LATER",
        "DAY-AFTER-TOMORROW",
        "DAILY",
        "TONIGHT",
    }
)
QUESTION_WORDS = frozenset({"WHAT", "WHERE", "WHEN", "WHY", "WHO", "HOW", "WHICH", "HOW-MANY", "HOW-MUCH"})
NEGATION = frozenset({"NOT", "NO", "NEVER"})
_FINGERSPELL_RE = re.compile(r"^[A-Z](-[A-Z])+$")
_NUMBER_RE = re.compile(r"^\d+$")
_SIGN_TOKEN_RE = re.compile(r"^[A-Z0-9][A-Z0-9'-]*$")


@dataclass(frozen=True)
class Token:
    """One gloss token and what the checker decided about it."""

    text: str
    status: str  # "sign", "number", "fingerspell" or "unsignable"
    sign: Sign | None = None
    note: str = ""


@dataclass
class CheckResult:
    """Everything the checker found in one gloss string."""

    gloss: str
    tokens: list[Token] = field(default_factory=list)
    breaks: list[str] = field(default_factory=list)

    @property
    def signable_rate(self) -> float:
        """Share of tokens that can be shown: a sign, a number or fingerspelling."""
        if not self.tokens:
            return 0.0
        shown = sum(1 for token in self.tokens if token.status != "unsignable")
        return shown / len(self.tokens)

    @property
    def ok(self) -> bool:
        """True when every token is signable and no grammar rule is broken."""
        return bool(self.tokens) and not self.breaks and self.signable_rate == 1.0


def _number_signable(digits: str, dictionary: Dictionary) -> bool:
    """Return True if a number has its own sign or every digit has one."""
    return digits in dictionary or all(digit in dictionary for digit in digits)


def classify(text: str, dictionary: Dictionary) -> Token:
    """Decide how one token will be shown."""
    if _NUMBER_RE.match(text):
        status = "number" if _number_signable(text, dictionary) else "unsignable"
        own_sign = dictionary.lookup(text)
        return Token(text, status, own_sign.sign if own_sign else None)
    if _FINGERSPELL_RE.match(text):
        word = text.replace("-", "")
        note = "has a sign" if len(word) > 1 and word in dictionary else ""
        return Token(text, "fingerspell", note=note)
    match = dictionary.lookup(text.replace("-", " "))
    if match is not None:
        return Token(text, "sign", match.sign)
    return Token(text, "unsignable")


def _grammar_breaks(words: list[str]) -> list[str]:
    """Check the written ISL order rules on the plain token texts."""
    breaks: list[str] = []
    for word in words:
        if word in BANNED:
            breaks.append(f"no-copula-or-article: {word}")
    time_positions = [i for i, word in enumerate(words) if word in TIME_WORDS]
    if time_positions and time_positions[0] != 0:
        breaks.append(f"time-first: {words[time_positions[0]]} at position {time_positions[0] + 1}")
    question_positions = [i for i, word in enumerate(words) if word in QUESTION_WORDS]
    if question_positions and question_positions[-1] != len(words) - 1:
        breaks.append(f"question-last: {words[question_positions[-1]]} is not last")
    for i, word in enumerate(words):
        if word in NEGATION and any(later not in NEGATION | QUESTION_WORDS for later in words[i + 1 :]):
            breaks.append(f"negation-after-verb: {word} comes before {words[i + 1]}")
    return breaks


def check(gloss: str, dictionary: Dictionary | None = None) -> CheckResult:
    """Check one gloss string: token statuses plus every broken rule."""
    dictionary = dictionary or load()
    result = CheckResult(gloss.strip())
    words = result.gloss.split()
    for word in words:
        if not _SIGN_TOKEN_RE.match(word):
            result.breaks.append(f"format: {word!r} is not an upper-case gloss token")
            result.tokens.append(Token(word, "unsignable", note="format"))
            continue
        token = classify(word, dictionary)
        if token.note == "has a sign":
            result.breaks.append(f"fingerspelled-a-sign: {word} has a sign")
        result.tokens.append(token)
    result.breaks.extend(_grammar_breaks(words))
    return result
