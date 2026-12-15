"""Abhi AI demo server: the model writes gloss, plain code decides everything else.

POST /api/translate {"text": "...", "compare": false}
  -> {"gloss": ..., "tokens": [...], "breaks": [...], "base": {...} | null}

Each token carries its status (sign, number, fingerspell, unsignable) and, for a
sign, the ISLRTC video to play. The model never picks a video.
Run: uvicorn app.main:app --port 7860
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from abhi.checker import CheckResult, check

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples.json"
BLUEPRINT = (ROOT.parent / "data" / "blueprint.md").read_text(encoding="utf-8")
BASE_MODEL = os.environ.get("ABHI_BASE_MODEL", "unsloth/gemma-3-4b-pt")
ADAPTER = os.environ.get("ABHI_ADAPTER", "")

app = FastAPI(title="Abhi AI")
app.add_middleware(GZipMiddleware, minimum_size=500)


class TranslateRequest(BaseModel):
    """A sentence to translate, and whether to also ask the plain base model."""

    text: str = Field(min_length=1, max_length=300)
    compare: bool = False


def token_view(result: CheckResult) -> list[dict[str, Any]]:
    """Turn checker tokens into what the page needs to show or play."""
    view = []
    for token in result.tokens:
        item: dict[str, Any] = {"text": token.text, "status": token.status}
        if token.sign is not None:
            item.update(title=token.sign.title, source=token.sign.source, video_id=token.sign.video_id)
        if token.status == "number" and token.sign is None:
            item["digits"] = list(token.text)
        view.append(item)
    return view


def describe(gloss: str) -> dict[str, Any]:
    """Check a gloss and return it with token statuses and broken rules."""
    result = check(gloss)
    return {
        "gloss": result.gloss,
        "tokens": token_view(result),
        "breaks": result.breaks,
        "signable_rate": round(result.signable_rate, 3),
    }


@lru_cache(maxsize=1)
def examples() -> dict[str, dict[str, str]]:
    """Return cached model outputs for the showcase sentences (instant demo, same results)."""
    return json.loads(EXAMPLES.read_text(encoding="utf-8")) if EXAMPLES.exists() else {}


@lru_cache(maxsize=1)
def model_and_tokenizer() -> tuple[Any, Any]:
    """Load Gemma 3 4B with the Abhi AI adapter once, on first use."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, ADAPTER)
    model.eval()
    return model, tokenizer


@lru_cache(maxsize=512)
def generate(text: str, system: str) -> str:
    """Write gloss for one sentence; 'base' turns the adapter off and adds the ISL rules."""
    import torch

    model, tokenizer = model_and_tokenizer()
    messages = [{"role": "user", "content": text}]
    if system == "base":
        messages.insert(0, {"role": "system", "content": BLUEPRINT})
    enc = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    with torch.no_grad():
        if system == "base":
            with model.disable_adapter():
                out = model.generate(**enc, max_new_tokens=32, do_sample=False)
        else:
            out = model.generate(**enc, max_new_tokens=32, do_sample=False)
    decoded = tokenizer.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
    return next((line.strip() for line in decoded.splitlines() if line.strip()), "")


def gloss_for(text: str, system: str) -> str:
    """Use the cached showcase answer when there is one, else run the model."""
    cached = examples().get(text.strip(), {}).get(system)
    return cached if cached is not None else generate(text.strip(), system)


@app.post("/api/translate")
def translate(request: TranslateRequest) -> dict[str, Any]:
    """Translate one sentence; optionally add the base model's answer for comparison."""
    reply = describe(gloss_for(request.text, "ours"))
    reply["base"] = describe(gloss_for(request.text, "base")) if request.compare else None
    return reply


@app.get("/api/examples")
def example_list() -> list[str]:
    """Return the showcase sentences shown as one-tap buttons."""
    return list(examples())


@app.get("/")
def index() -> FileResponse:
    """Serve the single-page app."""
    return FileResponse(ROOT / "static" / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
