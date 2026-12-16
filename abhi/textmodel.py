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


def text_checkpoint(repo_or_dir: str, cache: Path | None = None) -> Path:
    """Write a text-only copy of the checkpoint once (renamed weights + text config) and return it."""
    from safetensors.torch import save_file

    folder = local_checkpoint(repo_or_dir)
    config_data = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if "text_config" not in config_data:
        return folder
    name = repo_or_dir.strip("/").replace("/", "--")
    out = (cache or Path.home() / ".cache" / "abhi-ai") / f"{name}-text"
    if (out / "model.safetensors").exists() and (out / "generation_config.json").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    text = dict(config_data["text_config"], architectures=["Gemma3ForCausalLM"], model_type="gemma3_text")
    text.setdefault("torch_dtype", "bfloat16")
    (out / "config.json").write_text(json.dumps(text, indent=1), encoding="utf-8")
    generation = folder / "generation_config.json"  # holds the stop tokens; without it generation never ends
    if generation.exists():
        (out / "generation_config.json").write_text(generation.read_text(encoding="utf-8"), encoding="utf-8")
    save_file(text_state_dict(folder), str(out / "model.safetensors.partial"), metadata={"format": "pt"})
    (out / "model.safetensors.partial").rename(out / "model.safetensors")
    return out


def load_text_model(repo_or_dir: str) -> Any:
    """Load Gemma3ForCausalLM in bfloat16 from a text-only or image+text checkpoint."""
    import torch
    from transformers import Gemma3ForCausalLM

    model: Any = Gemma3ForCausalLM.from_pretrained(str(text_checkpoint(repo_or_dir)), dtype=torch.bfloat16)
    model.eval()
    return model
