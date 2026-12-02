"""`merge-check`: before shipping a checkpoint, compare the adapter as trained against the
merged weights (merge_and_unload), an optional int8 quantization of the merge, and an optional
other checkpoint (e.g. your FP8/AWQ export). Two kinds of evidence:

  token level  on the gold answers: mean gold-token NLL, top-1 agreement with the adapter, and KL
               from the adapter's next-token distribution (over its top-k tokens, to keep memory flat)
  field level  greedy generations scored like any run, so `diff` shows exactly which fields flipped

Needs the `torch` extra."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ..backends import Reply
from ..core.dataset import Dataset
from ..core.runner import Result
from ..core.scoring import parse_json, score, strict_json
from ..core.vision import Budget
from ..probes.diff import diff
from ..probes.run import record
from . import hf

TOP_K = 20


@dataclass
class TokenStats:
    nll: float = 0.0
    top1_agree: float = 0.0
    kl: float = 0.0
    max_kl: float = 0.0
    tokens: int = 0


@dataclass
class Variant:
    name: str
    tokens: TokenStats
    run: dict
    diff_vs_adapter: Any = None
    notes: list[str] = field(default_factory=list)


def _reference(model, batches) -> list[tuple[Any, Any, Any]]:
    """Per batch: (label positions, adapter top-k ids, adapter top-k log-probs)."""
    import torch

    refs = []
    with torch.no_grad():
        for b in batches:
            logits = model(**b).logits[0, :-1].float()
            labels = b["labels"][0, 1:]
            pos = (labels != -100).nonzero().squeeze(-1)
            lp = torch.log_softmax(logits[pos], -1)
            top = lp.topk(TOP_K, -1)
            refs.append((pos.cpu(), top.indices.cpu(), top.values.cpu()))
    return refs


def token_stats(model, batches, refs) -> TokenStats:
    import torch

    st = TokenStats()
    with torch.no_grad():
        for b, (pos, ids, ref_lp) in zip(batches, refs):
            dev = next(model.parameters()).device
            bb = {k: v.to(dev) for k, v in b.items()}
            logits = model(**bb).logits[0, :-1].float().cpu()
            labels = b["labels"][0, 1:].cpu()
            lp = torch.log_softmax(logits[pos], -1)
            st.nll += float(-lp.gather(-1, labels[pos].unsqueeze(-1)).sum())
            st.top1_agree += float((lp.argmax(-1) == ids[:, 0]).sum())
            # KL(adapter || variant) restricted to the adapter's top-k (renormalized on both sides)
            p = torch.softmax(ref_lp, -1)
            q = torch.log_softmax(lp.gather(-1, ids), -1)
            kl = (p * (torch.log(p + 1e-12) - q)).sum(-1)
            st.kl += float(kl.sum())
            st.max_kl = max(st.max_kl, float(kl.max()) if len(kl) else 0.0)
            st.tokens += len(pos)
    if st.tokens:
        st.nll /= st.tokens
        st.top1_agree /= st.tokens
        st.kl /= st.tokens
    return st


def generations(model, processor, ds: Dataset, budget: Budget | None, label: str, max_new_tokens: int) -> dict:
    results = []
    for it in ds.items:
        text, ms = hf.generate(model, processor, ds, it, budget, max_new_tokens)
        pred = parse_json(text)
        results.append(Result(it, label, Reply(text, ms, ms), pred, score(pred, it.gold, it.id), strict_json(text)))
    return record(results, ds, budget, label, {"backend": "hf-generate"})


def quantize_int8(model):
    """Dynamic int8 for nn.Linear (CPU). A stand-in for your real quantization when you don't have the export yet."""
    import torch
    from torch import nn

    try:
        from torch.ao.quantization import quantize_dynamic
    except ImportError as e:  # pragma: no cover
        raise SystemExit(f"int8 dynamic quantization unavailable in this torch build: {e}")
    engines = [e for e in torch.backends.quantized.supported_engines if e != "none"]
    if not engines:
        raise SystemExit("no quantized engine in this torch build (need fbgemm or qnnpack)")
    if torch.backends.quantized.engine in (None, "none"):
        torch.backends.quantized.engine = "fbgemm" if "fbgemm" in engines else engines[0]
    return quantize_dynamic(model.float().cpu(), {nn.Linear}, dtype=torch.qint8)


def merge_check(base: str, adapter: str, ds: Dataset, budget: Budget | None = None, quantize: str | None = None,
                compare: str | None = None, max_new_tokens: int = 512, limit: int | None = None,
                device: str | None = None, dtype: str = "bfloat16") -> list[Variant]:
    from peft import PeftModel

    ds = Dataset(ds.root, ds.items[:limit], ds.schema)
    model, processor = hf.load(base, device, dtype)
    dev = next(model.parameters()).device
    pm = PeftModel.from_pretrained(model, adapter).eval()
    batches = hf.batches(ds, processor, budget, dev)
    refs = _reference(pm, batches)

    variants = [Variant("adapter", token_stats(pm, batches, refs),
                        generations(pm, processor, ds, budget, "adapter", max_new_tokens))]
    merged = pm.merge_and_unload().eval()
    variants.append(Variant("merged", token_stats(merged, batches, refs),
                            generations(merged, processor, ds, budget, "merged", max_new_tokens)))
    if quantize == "int8":
        q = quantize_int8(merged)
        cpu_batches = [{k: v.cpu() for k, v in b.items()} for b in batches]
        v = Variant("merged-int8", token_stats(q, cpu_batches, refs),
                    generations(q, processor, ds, budget, "merged-int8", max_new_tokens))
        v.notes.append("dynamic int8 on CPU; your serving quantization (FP8/AWQ/GPTQ) can differ, pass it with --compare")
        variants.append(v)
    if compare:
        other, _ = hf.load(compare, device, dtype)
        variants.append(Variant(f"compare:{compare}", token_stats(other.eval(), batches, refs),
                                generations(other, processor, ds, budget, f"compare:{compare}", max_new_tokens)))
    for v in variants[1:]:
        v.diff_vs_adapter = diff(variants[0].run, v.run)
        if v.tokens.max_kl > 0.5:
            v.notes.append(f"max per-token KL {v.tokens.max_kl:.2f}: some positions changed their prediction a lot")
        if not math.isfinite(v.tokens.nll):
            v.notes.append("non-finite NLL: numerical problem in this variant")
    return variants
