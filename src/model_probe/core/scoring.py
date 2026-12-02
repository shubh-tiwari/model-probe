"""Field-level scoring of model replies against gold JSON."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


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
