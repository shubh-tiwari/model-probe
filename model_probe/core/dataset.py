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
from dataclasses import dataclass, field
from pathlib import Path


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
    schema_name: str | None = None  # stem of the item's schema file, e.g. "invoice"
    raw: dict = field(default_factory=dict, repr=False)  # the line as loaded, for `sample`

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
            schema_name=Path(d["schema"]).stem if d.get("schema") else None, raw=d,
        ))
    schema_path = Path(schema) if schema else root / "schema.json"
    return Dataset(root, items, json.loads(schema_path.read_text()) if schema_path.exists() else None)
