"""Generate ISL gloss for every test sentence with one model, greedy and repeatable.

Two systems are compared on the same sentences:
  ours  Gemma 3 4B + the Abhi AI adapter; the prompt is the sentence alone (as trained).
  base  the same Gemma 3 4B with no adapter; the prompt is the sentence plus the full
        ISL rules and examples from data/blueprint.md as the system message.
  instruct  Gemma 3 4B Instruct (Google's chat version) with the same rules: a stronger
        baseline than the raw base model, in its own chat format.

Usage:
  python scripts/generate.py --base BASE_DIR --system ours --adapter ADAPTER_DIR --out preds_ours.jsonl
  python scripts/generate.py --base BASE_DIR --system base --out preds_base.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from abhi.extract import extract_gloss
from abhi.textmodel import load_text_model

ROOT = Path(__file__).resolve().parent.parent
TEST_FILES = [ROOT / "data" / "test" / "islvt.csv", ROOT / "data" / "test" / "abhi_heldout.csv"]
BLUEPRINT = (ROOT / "data" / "blueprint.md").read_text(encoding="utf-8")


def test_rows() -> list[dict[str, str]]:
    """Return every test sentence with its id and source file."""
    rows: list[dict[str, str]] = []
    for path in TEST_FILES:
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rows.append({"id": row["id"], "set": path.stem, "sentence": row["sentence"]})
    return rows


def main() -> None:
    """Load the model once, then write one prediction per test sentence."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--system", choices=["ours", "base", "instruct"], required=True)
    parser.add_argument("--adapter")
    parser.add_argument(
        "--tokenizer", help="defaults to the adapter dir (its chat template was used in training)"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.adapter or args.base)
    if args.system == "instruct":
        model: Any = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16)
    else:
        model = load_text_model(args.base)
    if args.system == "ours":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    rows = test_rows()[: args.limit or None]
    with open(args.out, "w", encoding="utf-8") as out:
        for row in rows:
            messages = [{"role": "user", "content": row["sentence"]}]
            if args.system != "ours":
                messages.insert(0, {"role": "system", "content": BLUEPRINT})
            enc = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
            )
            enc = {key: value.to(device) for key, value in enc.items()}
            start = time.time()
            with torch.no_grad():
                generated = model.generate(**enc, max_new_tokens=32, do_sample=False)
            text = tokenizer.decode(generated[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
            record = dict(
                row,
                system=args.system,
                raw=text,
                gloss=extract_gloss(text),
                seconds=round(time.time() - start, 2),
            )
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(record["id"], "|", record["gloss"], flush=True)


if __name__ == "__main__":
    main()
