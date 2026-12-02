"""Backend protocol and the request/reply shapes every probe uses."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Protocol

from PIL import Image

from ..core.dataset import Item


@dataclass
class Request:
    item: Item
    prompt: str
    schema: dict | None
    constrained: bool = True
    image: Image.Image | None = None   # already resized / cropped
    text: str | None = None            # possibly trimmed context
    meta: dict = field(default_factory=dict)


@dataclass
class Reply:
    text: str
    ttft_ms: float
    total_ms: float
    prompt_tokens: int | None = None
    visual_tokens: int | None = None


class Backend(Protocol):
    name: str

    async def extract(self, req: Request) -> Reply: ...


def render_prompt(req: Request) -> str:
    parts = [req.prompt]
    if req.schema is not None:
        parts.append("JSON schema:\n" + json.dumps(req.schema, ensure_ascii=False))
    if req.text is not None:
        parts.append("Document:\n" + req.text)
    return "\n\n".join(parts)
