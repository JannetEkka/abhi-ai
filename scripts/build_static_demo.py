"""Build app/static/cache.json with every test sentence's answers, for the static demo.

Each entry holds Abhi AI's and the base model's answers, checked by the same code the
live server uses, so the demo works on free static hosting with no model server.

Usage: python scripts/build_static_demo.py
"""

from __future__ import annotations

import json
from pathlib import Path

from abhi.extract import extract_gloss
from app.main import describe

ROOT = Path(__file__).resolve().parent.parent


def load(name: str) -> dict[str, dict[str, str]]:
    """Read one predictions file keyed by test id."""
    path = ROOT / "results" / f"preds_{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {row["id"]: row for row in rows}


def main() -> None:
    """Write the cache with showcase sentences first, then every test sentence."""
    ours, base = load("ours"), load("base")
    showcase = list(json.loads((ROOT / "app" / "examples.json").read_text(encoding="utf-8")))
    by_sentence = {row["sentence"]: key for key, row in ours.items()}
    order = [s for s in showcase if s in by_sentence] + [s for s in by_sentence if s not in showcase]
    cache = {}
    for sentence in order:
        key = by_sentence[sentence]
        entry = describe(extract_gloss(ours[key]["raw"]))
        entry["base"] = describe(extract_gloss(base[key]["raw"]))
        entry["id"] = key
        cache[sentence] = entry
    out = ROOT / "app" / "static" / "cache.json"
    out.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    print(f"{len(cache)} sentences, {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
