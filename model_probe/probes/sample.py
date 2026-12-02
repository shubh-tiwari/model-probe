"""`sample`: pick a compact, stratified probe set from a large dataset so diagnose / pareto /
lora-plan finish in minutes. Items are bucketed by their slices (kind, document type, dense
layout, small text, long context, tags). Every bucket keeps at least one item; the rest of the
budget is split in proportion to bucket size. With a previous run, failing items are preferred."""

from __future__ import annotations

import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

from ..core.dataset import Dataset, Item
from ..core.slices import item_slices
from ..core.vision import Budget


def failures_by_item(run_file: dict | None) -> dict[str, int]:
    if not run_file:
        return {}
    return {it["id"]: sum(f["status"] != "correct" for f in it["fields"].values()) + (not it["valid_json"])
            for it in run_file["items"]}


def stratify(ds: Dataset, n: int, budget: Budget | None = None, run_file: dict | None = None,
             hard_share: float = 0.5, seed: int = 0) -> tuple[list[Item], dict[str, tuple[int, int]]]:
    """Return (chosen items, {bucket: (available, chosen)})."""
    rng = random.Random(seed)
    buckets: dict[str, list[Item]] = defaultdict(list)
    for it in ds.items:
        key = "|".join(s for s in item_slices(it, budget) if not s.startswith("tag:")) or "other"
        buckets[key].append(it)
    if n >= len(ds.items):
        return list(ds.items), {k: (len(v), len(v)) for k, v in buckets.items()}

    keys = sorted(buckets, key=lambda k: (-len(buckets[k]), k))
    quota = {k: 0 for k in keys}
    for k in keys[:n]:  # one per bucket first (largest buckets win if n < buckets)
        quota[k] = 1
    left = n - sum(quota.values())
    total = sum(len(buckets[k]) for k in keys)
    # largest remainder apportionment of what's left
    shares = {k: left * len(buckets[k]) / total for k in keys}
    for k in keys:
        quota[k] += int(shares[k])
    for k in sorted(keys, key=lambda k: -(shares[k] - int(shares[k])))[: n - sum(quota.values())]:
        quota[k] += 1
    for k in keys:  # never more than the bucket holds; hand the excess to buckets with room
        quota[k] = min(quota[k], len(buckets[k]))
    spare = n - sum(quota.values())
    for k in keys:
        if spare <= 0:
            break
        extra = min(spare, len(buckets[k]) - quota[k])
        quota[k] += extra
        spare -= extra

    fails = failures_by_item(run_file)
    chosen: list[Item] = []
    for k in keys:
        pool = buckets[k][:]
        rng.shuffle(pool)
        hard = sorted((it for it in pool if fails.get(it.id, 0) > 0), key=lambda it: -fails[it.id])
        n_hard = min(len(hard), round(quota[k] * hard_share)) if fails else 0
        pick = hard[:n_hard]
        pick += [it for it in pool if it not in pick][: quota[k] - len(pick)]
        chosen += pick
    order = {it.id: i for i, it in enumerate(ds.items)}
    chosen.sort(key=lambda it: order[it.id])
    return chosen, {k: (len(buckets[k]), quota[k]) for k in keys}


def write_subset(ds: Dataset, items: list[Item], out: str | Path, copy_files: bool = False) -> Path:
    """Write a new dataset dir. Image and schema paths point back at the source unless copy_files."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for it in items:
        d = dict(it.raw)
        for key in ("image", "schema"):
            if d.get(key):
                src = (ds.root / d[key]).resolve()
                if copy_files:
                    dst = out / d[key]
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                else:
                    d[key] = os.path.relpath(src, out.resolve())
        lines.append(json.dumps(d, ensure_ascii=False))
    (out / "items.jsonl").write_text("\n".join(lines) + "\n")
    for name in ("schema.json", "prompt.txt"):
        if (ds.root / name).exists():
            shutil.copy2(ds.root / name, out / name)
    return out
