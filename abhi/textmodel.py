"""Load Gemma 3 4B as the text-only model the Abhi AI adapter was trained on.

AutoScientist trained the LoRA adapter on the text-only Gemma 3 4B
(``Gemma3ForCausalLM``). Public checkpoints of Gemma 3 4B are the image+text
model, whose text layers are named ``language_model.model.*``. This module
reads those layers straight from the safetensors files, renames them to
``model.*`` and builds the text-only model, so nothing is re-hosted and the
adapter attaches exactly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PREFIXES = ("language_model.model.", "model.language_model.")


def local_checkpoint(repo_or_dir: str) -> Path:
    """Return a local folder for the checkpoint, downloading it from Hugging Face if needed."""
    path = Path(repo_or_dir)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    allow = ["*.json", "*.safetensors", "tokenizer*", "*.model"]
    return Path(snapshot_download(repo_or_dir, allow_patterns=allow))


def text_state_dict(folder: Path) -> dict[str, Any]:
    """Collect the language-model weights under text-only names."""
    from safetensors import safe_open

    tensors: dict[str, Any] = {}
    for shard in sorted(folder.glob("*.safetensors")):
        with safe_open(str(shard), "pt") as handle:
            for key in handle.keys():
                for prefix in PREFIXES:
                    if key.startswith(prefix):
                        tensors["model." + key[len(prefix) :]] = handle.get_tensor(key)
                if key.startswith("model.") and not key.startswith(PREFIXES) and "vision" not in key:
                    tensors.setdefault(key, handle.get_tensor(key))
    return tensors


def load_text_model(repo_or_dir: str) -> Any:
    """Build Gemma3ForCausalLM in bfloat16 from a text-only or image+text checkpoint."""
    import torch
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    folder = local_checkpoint(repo_or_dir)
    config_data = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    text_config = Gemma3TextConfig(**config_data.get("text_config", config_data))
    with torch.device("meta"):
        model = Gemma3ForCausalLM(text_config)
    state = text_state_dict(folder)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    missing = [key for key in missing if key != "lm_head.weight"]
    if missing or unexpected:
        raise RuntimeError(f"weights did not match: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.tie_weights()
    model.to(dtype=torch.bfloat16)  # type: ignore[arg-type]
    model.eval()
    return model
