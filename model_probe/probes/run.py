"""`run`: score one checkpoint on a calibration set and save every field's outcome, with slices,
so `diff` can compare checkpoints, merges or quantizations field by field."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..backends import Backend
from ..core.dataset import Dataset
from ..core.runner import Result, build, pct, run
from ..core.scoring import flatten
from ..core.slices import field_slices, item_slices, small_text_fields
from ..core.vision import Budget

VERSION = 1


def record(results: list[Result], ds: Dataset, budget: Budget | None, label: str, meta: dict | None = None) -> dict:
    """Turn scored results into the run-file shape (JSON-serializable)."""
    items = []
    for r in results:
        it = r.item
        gold, pred = flatten(it.gold), flatten(r.pred) if isinstance(r.pred, dict) else {}
        status = {k.split(":", 1)[1]: st for st, keys in (("correct", r.score.correct), ("wrong", r.score.wrong),
                                                         ("missing", r.score.missing)) for k in keys}
        schema = it.schema or ds.schema
        small = small_text_fields(it, budget)
        items.append({
            "id": it.id,
            "slices": item_slices(it, budget),
            "valid_json": r.pred is not None,
            "strict_json": r.strict,
            "ttft_ms": round(r.reply.ttft_ms, 1),
            "fields": {k: {"status": status[k], "gold": gold[k], "pred": pred.get(k),
                           "slices": field_slices(k, gold[k], schema, small)} for k in gold},
            "extra": [k.split(":", 1)[1] for k in r.score.extra],
        })
    return {"version": VERSION, "label": label, "dataset": str(ds.root),
            "budget_tokens": budget.max_tokens if budget else None, **(meta or {}), "items": items}


async def run_set(ds: Dataset, backend: Backend, budget: Budget | None, constrained: bool = True,
                  label: str = "run", meta: dict | None = None) -> dict:
    res = await run(backend, [("base", build(ds, it, budget if it.image else None, constrained)) for it in ds.items])
    return record(res, ds, budget, label, {"backend": backend.name, "constrained": constrained, **(meta or {})})


def save(run_file: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(run_file, indent=1, ensure_ascii=False) + "\n")


def load(path: str | Path) -> dict:
    d = json.loads(Path(path).read_text())
    if d.get("version") != VERSION or "items" not in d:
        raise SystemExit(f"{path} is not a model-probe run file")
    return d


def field_rows(run_file: dict):
    """Yield (item id, field path, field dict, all slices for that field)."""
    for it in run_file["items"]:
        for k, f in it["fields"].items():
            yield it["id"], k, f, ["all"] + it["slices"] + f["slices"]


def summary(run_file: dict) -> dict[str, Any]:
    total = correct = 0
    for _, _, f, _ in field_rows(run_file):
        total += 1
        correct += f["status"] == "correct"
    items = run_file["items"]
    ttfts = [it["ttft_ms"] for it in items]
    return {"fields": total, "accuracy": correct / total if total else 0.0,
            "valid_json": sum(it["valid_json"] for it in items) / len(items) if items else 0.0,
            "ttft_p50": pct(ttfts, 0.5), "ttft_mean": statistics.mean(ttfts) if ttfts else 0.0}


def slice_table(run_file: dict) -> dict[str, dict[str, float]]:
    """Field accuracy per slice: {slice: {"n": fields, "correct": k, "accuracy": k/n}}."""
    acc: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for _, _, f, slices in field_rows(run_file):
        for s in slices:
            acc[s][0] += 1
            acc[s][1] += f["status"] == "correct"
    return {s: {"n": n, "correct": c, "accuracy": c / n} for s, (n, c) in sorted(acc.items())}
