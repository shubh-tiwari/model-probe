"""Calibration sets and field-level scoring.

A dataset is a directory with `items.jsonl` (one item per line) and usually `schema.json`:

    {"id": "inv_001", "image": "images/inv_001.png", "gold": {...},
     "bboxes": {"total": [x0, y0, x1, y1], "line_items.3.amount": [...]}}
    {"id": "memo_07", "text": "long context ...", "gold": {...},
     "evidence": {"renewal_date": "renews on 14 March 2027"}}

An item may name its own schema file (`"schema": "schemas/invoice.json"`); otherwise the
dataset's `schema.json` applies. Image items exercise the VLM path; text items the LLM path. `bboxes` (pixels) and `evidence`
(substrings of `text`) are optional and power the crop / trim perturbations.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class Item:
    id: str
    gold: dict
    image: Path | None = None
    text: str | None = None
    bboxes: dict[str, list[float]] = field(default_factory=dict)
    evidence: dict[str, str] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    schema: dict | None = None  # per-item override of the dataset schema

    @property
    def kind(self) -> str:
        return "image" if self.image else "text"


@dataclass
class Dataset:
    root: Path
    items: list[Item]
    schema: dict | None

    @property
    def prompt(self) -> str:
        return (self.root / "prompt.txt").read_text().strip() if (self.root / "prompt.txt").exists() else DEFAULT_PROMPT


DEFAULT_PROMPT = "Extract the fields defined by the JSON schema from this document. Reply with JSON only."


def load_dataset(path: str | Path, schema: str | Path | None = None) -> Dataset:
    root = Path(path)
    items = []
    schemas: dict[str, dict] = {}
    for n, line in enumerate((root / "items.jsonl").read_text().splitlines(), 1):
        if not line.strip():
            continue
        d = json.loads(line)
        items.append(Item(
            id=str(d.get("id", n)), gold=d["gold"],
            image=(root / d["image"]) if d.get("image") else None, text=d.get("text"),
            bboxes=d.get("bboxes", {}), evidence=d.get("evidence", {}), meta=d.get("meta", {}),
            schema=schemas.setdefault(d["schema"], json.loads((root / d["schema"]).read_text())) if d.get("schema") else None,
        ))
    schema_path = Path(schema) if schema else root / "schema.json"
    return Dataset(root, items, json.loads(schema_path.read_text()) if schema_path.exists() else None)


# --------------------------------------------------------------------------- scoring


def flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    """{"a": {"b": 1}, "items": [{"x": 2}]} -> {"a.b": 1, "items.0.x": 2}. Nulls are dropped."""
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}{k}."))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}{i}."))
    elif obj is not None and obj != "":
        out[prefix[:-1]] = obj
    return out


_NUM = re.compile(r"^[^\d\-]{0,4}(-?[\d,]*\.?\d+)\s*[^\d]{0,4}$")
_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y", "%d.%m.%Y")


def normalize(v: Any) -> str:
    """Compare values the way a reviewer would: case, spacing, currency symbols, thousands
    separators and date formats don't matter."""
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (int, float)):
        return f"{float(v):.2f}"
    s = " ".join(str(v).split()).strip().lower()
    m = _NUM.match(s)
    if m and any(c.isdigit() for c in s):
        try:
            return f"{float(m.group(1).replace(',', '')):.2f}"
        except ValueError:
            pass
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return s


@dataclass
class FieldScore:
    correct: list[str] = field(default_factory=list)
    wrong: list[str] = field(default_factory=list)      # predicted, but not the gold value
    missing: list[str] = field(default_factory=list)    # gold has it, prediction doesn't
    extra: list[str] = field(default_factory=list)      # predicted, gold has nothing there

    @property
    def precision(self) -> float:
        n = len(self.correct) + len(self.wrong) + len(self.extra)
        return len(self.correct) / n if n else 1.0

    @property
    def recall(self) -> float:
        n = len(self.correct) + len(self.wrong) + len(self.missing)
        return len(self.correct) / n if n else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def __iadd__(self, o: "FieldScore") -> "FieldScore":
        for k in ("correct", "wrong", "missing", "extra"):
            getattr(self, k).extend(getattr(o, k))
        return self


def score(pred: dict | None, gold: dict, item_id: str = "") -> FieldScore:
    """Field-level comparison on flattened paths. `pred=None` (unparseable output) misses everything."""
    g = flatten(gold)
    p = flatten(pred) if isinstance(pred, dict) else {}
    tag = f"{item_id}:" if item_id else ""
    s = FieldScore()
    for k, gv in g.items():
        if k not in p:
            s.missing.append(tag + k)
        elif normalize(p[k]) == normalize(gv):
            s.correct.append(tag + k)
        else:
            s.wrong.append(tag + k)
    s.extra = [tag + k for k in p if k not in g]
    return s


def parse_json(text: str) -> dict | None:
    """Parse a model reply. Tolerates ```json fences and prose around one JSON object; returns
    None when there is no valid object (that is a format failure, scored separately)."""
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        v = json.loads(t)
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        pass
    start, end = t.find("{"), t.rfind("}")
    if 0 <= start < end:
        try:
            v = json.loads(t[start:end + 1])
            return v if isinstance(v, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def strict_json(text: str) -> bool:
    """True when the reply is exactly one JSON object, nothing around it."""
    try:
        return isinstance(json.loads(text), dict)
    except json.JSONDecodeError:
        return False
