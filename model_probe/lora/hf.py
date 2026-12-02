"""Load a Hugging Face model and turn a calibration set into supervised batches
(prompt tokens masked, gold JSON as the target). Needs the `torch` extra."""

from __future__ import annotations

import json

from ..core.dataset import Dataset, Item
from ..core.runner import page
from ..core.vision import Budget, resize_to_budget


def device_default() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load(model_id: str, device: str | None = None, dtype: str = "bfloat16"):
    import torch
    import transformers as tf

    device = device or device_default()
    kw = {"dtype": getattr(torch, dtype)}
    try:
        processor = tf.AutoProcessor.from_pretrained(model_id)
    except Exception:
        processor = tf.AutoTokenizer.from_pretrained(model_id)
    model = None
    for cls in ("AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModelForCausalLM"):
        auto = getattr(tf, cls, None)
        if auto is None:
            continue
        try:
            model = auto.from_pretrained(model_id, **kw)
            break
        except (ValueError, KeyError):
            continue
    if model is None:
        raise SystemExit(f"could not load {model_id} as an image-text or causal LM")
    return model.to(device), processor


def _messages(ds: Dataset, it: Item, with_answer: bool) -> list[dict]:
    from ..backends import Request, render_prompt

    prompt = render_prompt(Request(item=it, prompt=ds.prompt, schema=it.schema or ds.schema, text=it.text))
    if it.image:
        user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
    else:
        user = {"role": "user", "content": [{"type": "text", "text": prompt}]}
    msgs = [user]
    if with_answer:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": json.dumps(it.gold, ensure_ascii=False)}]})
    return msgs


def batches(ds: Dataset, processor, budget: Budget | None, device: str, limit: int | None = None) -> list[dict]:
    """One example per batch (pages differ in size). Labels are -100 on the prompt."""
    import torch

    out = []
    tok = getattr(processor, "tokenizer", processor)
    for it in ds.items[:limit]:
        full = processor.apply_chat_template(_messages(ds, it, True), tokenize=False)
        head = processor.apply_chat_template(_messages(ds, it, False), tokenize=False, add_generation_prompt=True)
        if it.image:
            if not hasattr(processor, "image_processor"):
                raise SystemExit("this dataset has images but no image processor loaded for the model "
                                 "(text-only model, or a missing dependency such as torchvision)")
            img = page(it)
            img = resize_to_budget(img, budget) if budget else img
            enc = processor(text=[full], images=[img], return_tensors="pt")
            n_head = processor(text=[head], images=[img], return_tensors="pt")["input_ids"].shape[1]
        else:
            enc = tok(full, return_tensors="pt", add_special_tokens=False)
            n_head = tok(head, return_tensors="pt", add_special_tokens=False)["input_ids"].shape[1]
        labels = enc["input_ids"].clone()
        labels[:, :n_head] = -100
        enc = {k: v.to(device) for k, v in enc.items() if isinstance(v, torch.Tensor)}
        enc["labels"] = labels.to(device)
        out.append(enc)
    return out


def prompt_inputs(ds: Dataset, it: Item, processor, budget: Budget | None, device) -> dict:
    """Tokenized prompt (no answer) ready for generate()."""
    import torch

    head = processor.apply_chat_template(_messages(ds, it, False), tokenize=False, add_generation_prompt=True)
    if it.image:
        img = page(it)
        img = resize_to_budget(img, budget) if budget else img
        enc = processor(text=[head], images=[img], return_tensors="pt")
    else:
        enc = getattr(processor, "tokenizer", processor)(head, return_tensors="pt", add_special_tokens=False)
    return {k: v.to(device) for k, v in enc.items() if isinstance(v, torch.Tensor)}


def generate(model, processor, ds: Dataset, it: Item, budget: Budget | None, max_new_tokens: int = 512) -> tuple[str, float]:
    """Greedy decode; returns (text, milliseconds)."""
    import time

    import torch

    enc = prompt_inputs(ds, it, processor, budget, next(model.parameters()).device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    ms = (time.perf_counter() - t0) * 1000
    tok = getattr(processor, "tokenizer", processor)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True), ms
