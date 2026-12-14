"""Filter Adaption output into the training set: every row must pass the checker.

Writes data/train/abhi_train.jsonl (prompt, completion, language) and
data/train/drop_report.json, which counts every dropped row and why.
Any sentence in the test set (data/test/*.csv, column "sentence") is kept out.

Usage: python scripts/build_training_set.py data/adaption/run1_raw.csv [more.csv ...]
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

from abhi.checker import check

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "train"
TEST_DIR = ROOT / "data" / "test"
# Rows whose "sentence" is an instruction about data, not something said to a person.
META_RE = re.compile(
    r"\b(dataset|datasets|utterance|annotat\w*|semantic\w*|generate|craft|infer|label\w*|"
    r"translate|gloss|prompt|corpus|token\w*|paraphras\w*|interpret\w*|acronym|sentiment|intent\w*|"
    r"classif\w*|extract\w*|summar\w*|analy[sz]\w*|evaluat\w*|assess\w*|tone|verbs?|nouns?|adjectives?|"
    r"adverbs?|pronouns?|sentences?|synonyms?|antonyms?|grammar|speech|bilingual\w*|cognitive)\b",
    re.I,
)


def clean_prompt(text: str) -> str:
    """Keep the sentence only: Adaption appends context after a blank line."""
    return text.split("\n\n")[0].strip()


def test_sentences() -> set[str]:
    """Return every test-set sentence, lower-cased, so training can't contain it."""
    sentences: set[str] = set()
    for path in TEST_DIR.glob("*.csv"):
        with path.open(encoding="utf-8") as handle:
            sentences.update(row["sentence"].strip().lower() for row in csv.DictReader(handle))
    return sentences


def drop_reason(prompt: str, completion: str, held_out: set[str], seen: set[str]) -> str:
    """Return why a row is dropped, or an empty string to keep it."""
    if not prompt or not completion:
        return "empty"
    if META_RE.search(prompt) or len(prompt.split()) > 25:
        return "not-a-sentence"
    if prompt.lower() in held_out:
        return "in-test-set"
    if prompt.lower() in seen:
        return "duplicate"
    result = check(completion)
    if not result.tokens:
        return "empty"
    if result.breaks:
        return result.breaks[0].split(":")[0]
    if result.signable_rate < 1.0:
        return "word-without-sign"
    return ""


def main() -> None:
    """Filter every input file and write the training set and the drop report."""
    held_out, seen = test_sentences(), set()
    kept: list[dict[str, str]] = []
    reasons: Counter[str] = Counter()
    for path in sys.argv[1:]:
        with open(path, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                prompt = clean_prompt(row.get("enhanced_prompt") or row.get("sentence") or "")
                completion = (row.get("enhanced_completion") or "").strip()
                reason = drop_reason(prompt, completion, held_out, seen)
                if reason:
                    reasons[reason] += 1
                    continue
                seen.add(prompt.lower())
                language = row.get("target_language_code") or "original"
                kept.append({"prompt": prompt, "completion": completion, "language": language})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "abhi_train.jsonl").open("w", encoding="utf-8") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "kept": len(kept),
        "dropped": sum(reasons.values()),
        "dropped_by_reason": dict(reasons.most_common()),
        "kept_by_language": dict(Counter(row["language"] for row in kept)),
    }
    (OUT_DIR / "drop_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
