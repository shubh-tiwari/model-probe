"""Slices: named subsets of items and fields, so two checkpoints with the same overall score can
be told apart by *where* they fail.

Item slices come from the data (kind, document type, dense layout, small text after resizing,
long context) plus any `meta.tags` you add. Field slices come from the schema and gold value
(numeric, date, inside an array, optional)."""

from __future__ import annotations

import re
from typing import Any

from PIL import Image

from .dataset import Item
from .scoring import normalize
from .vision import Budget, scale_for

SMALL_TEXT_PX = 8.0
LONG_TEXT_CHARS = 6000
DENSE_ROWS = 15


def text_heights(item: Item) -> dict[str, float]:
    """Native text height per field: meta.text_px if given, else ~70% of the box height."""
    out = {k: (b[3] - b[1]) * 0.7 for k, b in item.bboxes.items()}
    out.update(item.meta.get("text_px", {}))
    return out


def item_slices(item: Item, budget: Budget | None = None) -> list[str]:
    s = [f"kind:{item.kind}"]
    if item.schema_name or item.meta.get("doc_type"):
        s.append(f"doc:{item.meta.get('doc_type') or item.schema_name}")
    if item.meta.get("rows", 0) >= DENSE_ROWS or len(item.bboxes) >= 2 * DENSE_ROWS:
        s.append("layout:dense")
    small = small_text_fields(item, budget)
    if small and len(small) * 2 >= len(text_heights(item)):
        s.append("text:small")  # most of the page's text is below SMALL_TEXT_PX after resizing
    if item.text is not None and len(item.text) > LONG_TEXT_CHARS:
        s.append("context:long")
    s += [f"tag:{t}" for t in item.meta.get("tags", [])]
    return s


def small_text_fields(item: Item, budget: Budget | None) -> set[str]:
    """Fields whose text falls below SMALL_TEXT_PX at this budget."""
    if item.image is None or budget is None:
        return set()
    heights = text_heights(item)
    if not heights:
        return set()
    with Image.open(item.image) as im:
        w, h = im.size
    scale = scale_for(h, w, budget)
    return {k for k, px in heights.items() if px * scale < SMALL_TEXT_PX}


def schema_node(schema: dict | None, path: str) -> tuple[dict, bool]:
    """(schema node, required?) for a flattened path like 'line_items.3.amount'."""
    node: Any = schema or {}
    required = True
    for part in path.split("."):
        if part.isdigit():
            node = node.get("items", {}) if isinstance(node, dict) else {}
            continue
        props = node.get("properties", {}) if isinstance(node, dict) else {}
        req = node.get("required") if isinstance(node, dict) else None
        if req is not None and part not in req:
            required = False
        node = props.get(part, {})
    return (node if isinstance(node, dict) else {}), required


_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def field_slices(path: str, gold: Any, schema: dict | None, small: set[str] | None = None) -> list[str]:
    s = ["field:small-text"] if small and path in small else []
    if any(p.isdigit() for p in path.split(".")):
        s.append("field:in-array")
    if isinstance(gold, (int, float)) and not isinstance(gold, bool):
        s.append("field:numeric")
    elif isinstance(gold, str) and _ISO.match(normalize(gold)):
        s.append("field:date")
    node, required = schema_node(schema, path)
    if not required:
        s.append("field:optional")
    if path.count(".") - sum(p.isdigit() for p in path.split(".")) >= 2:
        s.append("field:nested")
    return s
