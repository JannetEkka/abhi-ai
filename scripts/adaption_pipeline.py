"""Run the Adaption steps for the Abhi AI dataset, one command at a time.

Every call that can spend credits is estimated first; real runs need --go.
Each call is appended to data/adaption_log.jsonl (no keys are written).

  python scripts/adaption_pipeline.py upload data/seed/seed_sentences_en.csv
  python scripts/adaption_pipeline.py adapt DATASET_ID [--similar N] [--go]
  python scripts/adaption_pipeline.py status DATASET_ID
  python scripts/adaption_pipeline.py download DATASET_ID OUT_PATH
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

from adaption import Adaption

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "data" / "adaption_log.jsonl"
BLUEPRINT = (ROOT / "data" / "blueprint.md").read_text(encoding="utf-8")


def log(step: str, payload: Any) -> None:
    """Append one call and its response to the spend log."""
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "step": step, "response": payload}
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")


def dump(obj: Any) -> Any:
    """Turn an SDK response into plain JSON-able data."""
    return obj.model_dump() if hasattr(obj, "model_dump") else obj


def upload(client: Adaption, path: str) -> None:
    """Upload a seed CSV as a new dataset."""
    result = dump(client.datasets.upload_file(path, name=Path(path).stem))
    log("upload", result)
    print(json.dumps(result, indent=2, default=str))


def adapt(
    client: Adaption, dataset_id: str, similar: int, translate: bool, completion: str, go: bool
) -> None:
    """Write gloss with the Blueprint; optionally add similar rows and translate to bn and hi."""
    mapping: dict[str, Any] = {"prompt": "sentence"}
    if completion:
        mapping["completion"] = completion
    kwargs: dict[str, Any] = {
        "column_mapping": mapping,
        "brand_controls": {"length": "minimal", "blueprint": BLUEPRINT},
        "recipe_specification": {"recipes": {"reasoning_traces": False, "deduplication": True}},
    }
    if translate:
        kwargs["translate"] = {"languages": ["bn", "hi"], "sample_rate": 1.0}
    if similar:
        kwargs["expand"] = {"similar_rows": similar}
    estimate = dump(client.datasets.adapt(dataset_id, estimate=True, **kwargs))
    log("adapt-estimate", estimate)
    print(json.dumps(estimate, indent=2, default=str))
    if go:
        result = dump(client.datasets.adapt(dataset_id, **kwargs))
        log("adapt-run", result)
        print(json.dumps(result, indent=2, default=str))


def status(client: Adaption, dataset_id: str) -> None:
    """Print the dataset's status."""
    print(json.dumps(dump(client.datasets.get_status(dataset_id)), indent=2, default=str))


def download(client: Adaption, dataset_id: str, out: str) -> None:
    """Download the finished dataset to a local file."""
    result = dump(client.datasets.download(dataset_id))
    url = result.get("url") or result.get("download_url") if isinstance(result, dict) else None
    if not url:
        print(json.dumps(result, indent=2, default=str))
        return
    with urllib.request.urlopen(url, timeout=120) as response:
        Path(out).write_bytes(response.read())
    print(f"saved {out}")


def main() -> None:
    """Parse the command line and run one step."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("upload").add_argument("path")
    p_adapt = sub.add_parser("adapt")
    p_adapt.add_argument("dataset_id")
    p_adapt.add_argument("--similar", type=int, default=0)
    p_adapt.add_argument("--translate", action="store_true")
    p_adapt.add_argument("--completion", default="")
    p_adapt.add_argument("--go", action="store_true")
    sub.add_parser("status").add_argument("dataset_id")
    p_dl = sub.add_parser("download")
    p_dl.add_argument("dataset_id")
    p_dl.add_argument("out")
    args = parser.parse_args()
    client = Adaption()
    if args.cmd == "upload":
        upload(client, args.path)
    elif args.cmd == "adapt":
        adapt(client, args.dataset_id, args.similar, args.translate, args.completion, args.go)
    elif args.cmd == "status":
        status(client, args.dataset_id)
    else:
        download(client, args.dataset_id, args.out)


if __name__ == "__main__":
    main()
