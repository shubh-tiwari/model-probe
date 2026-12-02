"""Shared plumbing: build requests for an item at a budget, run them, score the replies."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from PIL import Image

from ..backends import Backend, Reply, Request
from .dataset import Dataset, Item
from .scoring import FieldScore, parse_json, score, strict_json
from .vision import Budget, crop_to, resize_to_budget, scale_for, visual_tokens


@dataclass
class Result:
    item: Item
    variant: str
    reply: Reply
    pred: dict | None
    score: FieldScore
    strict: bool


_IMAGES: dict[str, Image.Image] = {}


def page(item: Item) -> Image.Image:
    key = str(item.image)
    if key not in _IMAGES:
        with Image.open(item.image) as im:
            _IMAGES[key] = im.convert("RGB")
    return _IMAGES[key]


def build(ds: Dataset, item: Item, budget: Budget | None, constrained: bool = True,
          crop_field: str | None = None, trim_field: str | None = None) -> Request:
    req = Request(item=item, prompt=ds.prompt, schema=item.schema or ds.schema, constrained=constrained)
    if item.image is not None:
        img = page(item)
        if crop_field:
            img, _ = crop_to(img, item.bboxes[crop_field])
            req.meta["crop_field"] = crop_field
        b = budget or Budget(img.width * img.height)
        req.image = resize_to_budget(img, b)
        req.meta.update(scale=scale_for(img.height, img.width, b),
                        visual_tokens=visual_tokens(img.height, img.width, b))
        if crop_field:  # scale relative to the original page pixels
            req.meta["scale"] = req.image.width / img.width
    if item.text is not None:
        req.text = item.text
        if trim_field:
            ev = item.evidence.get(trim_field.split(".")[0]) or item.evidence.get(trim_field)
            req.text = trim(item.text, ev) if ev else item.text
            req.meta["trim_field"] = trim_field
    return req


def trim(text: str, evidence: str, window: int = 600) -> str:
    i = text.find(evidence)
    if i < 0:
        return text
    return text[max(0, i - window): i + len(evidence) + window]


async def run(backend: Backend, reqs: list[tuple[str, Request]]) -> list[Result]:
    async def one(variant: str, req: Request) -> Result:
        reply = await backend.extract(req)
        pred = parse_json(reply.text)
        s = score(pred, req.item.gold, req.item.id)
        return Result(req.item, variant, reply, pred, s, strict_json(reply.text))
    return list(await asyncio.gather(*(one(v, r) for v, r in reqs)))


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]
