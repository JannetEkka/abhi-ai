"""Each checker rule has at least 3 passing and 3 failing examples (brief, section 7)."""

from __future__ import annotations

import pytest

from abhi.checker import check

PASS_ALL = [
    "TOMORROW MORNING 10 APPOINTMENT YOU",
    "TODAY DOCTOR COME NOT",
    "MEDICINE TAKE AFTER FOOD",
    "YOUR NAME WHAT",
    "R-U-M-P-A HOSPITAL GO",
    "MONDAY HOSPITAL COME",
]


@pytest.mark.parametrize("gloss", PASS_ALL)
def test_good_gloss_passes(gloss: str) -> None:
    """Clean ISL gloss: every token signable and no rule broken."""
    result = check(gloss)
    assert result.breaks == []
    assert result.signable_rate == 1.0
    assert result.ok


@pytest.mark.parametrize(
    ("gloss", "rule"),
    [
        ("YOUR APPOINTMENT IS TOMORROW", "no-copula-or-article"),
        ("THE DOCTOR COME", "no-copula-or-article"),
        ("YOU ARE SICK", "no-copula-or-article"),
        ("A MEDICINE TAKE", "no-copula-or-article"),
    ],
)
def test_copula_and_article_fail(gloss: str, rule: str) -> None:
    """IS/AM/ARE/THE/A have no place in ISL gloss."""
    assert any(b.startswith(rule) for b in check(gloss).breaks)


@pytest.mark.parametrize(
    ("gloss", "rule"),
    [
        ("APPOINTMENT TOMORROW", "time-first"),
        ("DOCTOR COME MONDAY", "time-first"),
        ("YOU HOSPITAL GO TODAY", "time-first"),
    ],
)
def test_time_not_first_fails(gloss: str, rule: str) -> None:
    """A time sign must open the sentence."""
    assert any(b.startswith(rule) for b in check(gloss).breaks)


@pytest.mark.parametrize(
    ("gloss", "rule"),
    [
        ("WHAT YOUR NAME", "question-last"),
        ("WHERE HOSPITAL", "question-last"),
        ("WHY YOU SICK", "question-last"),
    ],
)
def test_question_not_last_fails(gloss: str, rule: str) -> None:
    """The question word closes the sentence."""
    assert any(b.startswith(rule) for b in check(gloss).breaks)


@pytest.mark.parametrize(
    ("gloss", "rule"),
    [
        ("NOT DOCTOR COME", "negation-after-verb"),
        ("YOU NOT EAT", "negation-after-verb"),
        ("TODAY NOT MEDICINE TAKE", "negation-after-verb"),
    ],
)
def test_negation_before_verb_fails(gloss: str, rule: str) -> None:
    """NOT follows the verb."""
    assert any(b.startswith(rule) for b in check(gloss).breaks)


@pytest.mark.parametrize("gloss", ["YOU EAT NOT", "DOCTOR COME NOT", "YOU COME NOT WHY"])
def test_negation_after_verb_passes(gloss: str) -> None:
    """NOT at the end, or before a closing question word, is fine."""
    assert not any(b.startswith("negation") for b in check(gloss).breaks)


@pytest.mark.parametrize("gloss", ["DOCTOR XYLOPHONIST", "TWICE MEDICINE", "HOSPITAL SCHEDULIFY"])
def test_word_without_sign_is_unsignable(gloss: str) -> None:
    """A word ISLRTC has no video for is marked unsignable, never faked."""
    result = check(gloss)
    assert any(t.status == "unsignable" for t in result.tokens)
    assert result.signable_rate < 1.0
    assert not result.ok


@pytest.mark.parametrize("gloss", ["D-O-C-T-O-R COME", "H-O-S-P-I-T-A-L GO", "W-A-T-E-R GIVE"])
def test_fingerspelling_a_word_that_has_a_sign_fails(gloss: str) -> None:
    """Fingerspelling is for names; spelling out a word with a sign is a cheat."""
    assert any(b.startswith("fingerspelled-a-sign") for b in check(gloss).breaks)


@pytest.mark.parametrize("gloss", ["R-U-M-P-A COME", "A-S-H-A DOCTOR", "K-O-L-K-A-T-A-X GO"])
def test_fingerspelled_names_are_signable(gloss: str) -> None:
    """Names spelled letter by letter count as shown."""
    result = check(gloss)
    assert result.tokens[0].status == "fingerspell"
    assert not any(b.startswith("fingerspelled-a-sign") for b in result.breaks)


@pytest.mark.parametrize("gloss", ["Your appointment tomorrow", "TOMORROW, DOCTOR", "कल DOCTOR"])
def test_non_gloss_text_fails_format(gloss: str) -> None:
    """Lower case, punctuation or another script is not gloss."""
    assert any(b.startswith("format") for b in check(gloss).breaks)


def test_number_without_own_sign_spells_digits() -> None:
    """25 has no video of its own but 2 and 5 do, so it can be shown."""
    token = check("25").tokens[0]
    assert token.status == "number"
