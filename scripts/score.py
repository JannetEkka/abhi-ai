"""Score model predictions with plain code only: the checker and chrF. No model judges.

For each system and test set it reports:
  signable_rate      share of output words that can be shown (ISLRTC sign, number or name spelling)
  fully_signable     share of sentences where every word can be shown
  breaks_per_sentence  ISL grammar rules broken, on average (checker rules)
  valid_gloss        share of outputs that are gloss at all (capitals, no other script)
  chrF               similarity to the human gloss (ISLVT only), sacrebleu chrF

Usage: python scripts/score.py results/preds_base.jsonl results/preds_ours.jsonl > results/scores.json
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from sacrebleu.metrics import CHRF

from abhi.checker import check
from abhi.extract import extract_gloss

ROOT = Path(__file__).resolve().parent.parent


def human_gloss() -> dict[str, str]:
    """Return ISLVT id -> human-written gloss."""
    with (ROOT / "data" / "test" / "islvt.csv").open(encoding="utf-8") as handle:
        return {row["id"]: row["gloss_human"] for row in csv.DictReader(handle)}


def language_of(record: dict[str, Any]) -> str:
    """Return en, bn, hi or cheat for a test id."""
    if record["set"] == "islvt":
        return "en"
    if record["id"].startswith("c"):
        return "cheat"
    return str(record["id"]).rsplit("-", 1)[-1]


def summarise(records: list[dict[str, Any]], refs: dict[str, str]) -> dict[str, Any]:
    """Compute every metric for one group of predictions."""
    results = [check(r["gloss"]) for r in records]
    n = len(results)
    words = sum(len(res.tokens) for res in results)
    shown = sum(sum(t.status != "unsignable" for t in res.tokens) for res in results)
    summary: dict[str, Any] = {
        "sentences": n,
        "signable_rate": round(shown / words, 3) if words else 0.0,
        "fully_signable": round(sum(res.signable_rate == 1.0 for res in results) / n, 3),
        "breaks_per_sentence": round(sum(len(res.breaks) for res in results) / n, 3),
        "valid_gloss": round(
            sum(not any(b.startswith("format") for b in res.breaks) for res in results) / n, 3
        ),
        "all_rules_and_signs_ok": round(sum(res.ok for res in results) / n, 3),
    }
    paired = [(r["gloss"], refs[r["id"]]) for r in records if r["id"] in refs]
    if paired:
        hyps, gold = zip(*((h.upper(), g.upper()) for h, g in paired), strict=True)
        summary["chrF_vs_human"] = round(CHRF().corpus_score(list(hyps), [list(gold)]).score, 1)
    return summary


def main() -> None:
    """Group predictions by system, then by language, and print the scores as JSON."""
    refs = human_gloss()
    groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for path in sys.argv[1:]:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                record["gloss"] = extract_gloss(record["raw"])
                lang = language_of(record)
                groups[record["system"]][f"{record['set']}:{lang}"].append(record)
                if lang != "cheat":
                    groups[record["system"]]["all"].append(record)
    report = {
        system: {name: summarise(recs, refs) for name, recs in sorted(by.items())}
        for system, by in groups.items()
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
