"""Visual token arithmetic for dynamic-resolution VLMs, and the image perturbations.

Qwen2-VL / Qwen2.5-VL: 14 px patches merged 2x2, so one visual token covers 28x28 px.
Qwen3-VL: 16 px patches merged 2x2, 32x32 px per token. The image is resized so both sides are
multiples of that factor and the area falls inside [min_pixels, max_pixels].
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from PIL import Image

FACTORS = {"qwen2-vl": 28, "qwen2.5-vl": 28, "qwen3-vl": 32}
DEFAULT_MIN_PIXELS = 4 * 28 * 28


@dataclass(frozen=True)
class Budget:
    max_pixels: int
    min_pixels: int = DEFAULT_MIN_PIXELS
    factor: int = 28

    @classmethod
    def from_tokens(cls, tokens: int, factor: int = 28, min_pixels: int = DEFAULT_MIN_PIXELS) -> "Budget":
        return cls(tokens * factor * factor, min(min_pixels, tokens * factor * factor), factor)

    @property
    def max_tokens(self) -> int:
        return self.max_pixels // (self.factor * self.factor)


def smart_resize(height: int, width: int, budget: Budget) -> tuple[int, int]:
    """Same rule as the Qwen-VL image processors: round to the factor, then scale into the pixel range."""
    f = budget.factor
    if max(height, width) / max(1, min(height, width)) > 200:
        raise ValueError(f"aspect ratio over 200: {width}x{height}")
    h = max(f, round(height / f) * f)
    w = max(f, round(width / f) * f)
    if h * w > budget.max_pixels:
        beta = math.sqrt(height * width / budget.max_pixels)
        h = max(f, math.floor(height / beta / f) * f)
        w = max(f, math.floor(width / beta / f) * f)
    elif h * w < budget.min_pixels:
        beta = math.sqrt(budget.min_pixels / (height * width))
        h = math.ceil(height * beta / f) * f
        w = math.ceil(width * beta / f) * f
    return h, w


def visual_tokens(height: int, width: int, budget: Budget) -> int:
    h, w = smart_resize(height, width, budget)
    return (h // budget.factor) * (w // budget.factor)


def scale_for(height: int, width: int, budget: Budget) -> float:
    """Linear scale the model sees the page at (1.0 = native pixels)."""
    h, w = smart_resize(height, width, budget)
    return math.sqrt((h * w) / (height * width))


def resize_to_budget(img: Image.Image, budget: Budget) -> Image.Image:
    """Resize client-side so any endpoint sees exactly this budget (as long as the server's own
    max_pixels is not lower, which `model-probe budget` checks)."""
    h, w = smart_resize(img.height, img.width, budget)
    return img if (h, w) == (img.height, img.width) else img.convert("RGB").resize((w, h), Image.Resampling.BICUBIC)


def crop_to(img: Image.Image, box: list[float], pad: float = 0.5) -> tuple[Image.Image, list[float]]:
    """Crop around a field's box with `pad` x its height of context; returns the crop and the
    box's coordinates inside it."""
    x0, y0, x1, y1 = box
    m = max(8.0, (y1 - y0) * pad * 4)
    cx0, cy0 = max(0, int(x0 - m)), max(0, int(y0 - m))
    cx1, cy1 = min(img.width, int(x1 + m)), min(img.height, int(y1 + m))
    return img.crop((cx0, cy0, cx1, cy1)), [x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0]
