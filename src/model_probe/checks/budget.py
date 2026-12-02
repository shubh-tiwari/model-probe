"""Serving sanity checks you can run before spending GPU time: how many visual tokens each page
costs, whether small text survives the resize, whether the server will resize again, and whether
the request fits the context window."""

from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image

from ..core.dataset import Dataset
from ..core.vision import Budget, scale_for, smart_resize, visual_tokens


@dataclass
class BudgetReport:
    budget: Budget
    pages: int = 0
    tokens: list[int] = field(default_factory=list)
    small_fields: list[tuple[str, str, float]] = field(default_factory=list)  # item, field, px after resize
    measured_fields: int = 0
    server_downscaled: list[str] = field(default_factory=list)
    upscaled: list[str] = field(default_factory=list)
    overflow: list[tuple[str, int]] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    @property
    def mean_tokens(self) -> float:
        return sum(self.tokens) / len(self.tokens) if self.tokens else 0.0


def field_heights(item) -> dict[str, float]:
    """Native text height per field: from meta.text_px if present, else ~70% of the box height."""
    out = {k: (b[3] - b[1]) * 0.7 for k, b in item.bboxes.items()}
    out.update(item.meta.get("text_px", {}))
    return out


def check(ds: Dataset, budget: Budget, server_max_pixels: int | None = None, max_model_len: int | None = None,
          prompt_tokens: int = 400, max_output_tokens: int = 1024, min_text_px: float = 8.0) -> BudgetReport:
    rep = BudgetReport(budget)
    for it in ds.items:
        need = prompt_tokens + max_output_tokens
        if it.image:
            with Image.open(it.image) as im:
                w, h = im.size
            rep.pages += 1
            vt = visual_tokens(h, w, budget)
            rep.tokens.append(vt)
            need += vt
            rh, rw = smart_resize(h, w, budget)
            if rh * rw > h * w * 1.05:
                rep.upscaled.append(it.id)
            if server_max_pixels and rh * rw > server_max_pixels:
                rep.server_downscaled.append(it.id)
            s = scale_for(h, w, budget)
            if server_max_pixels:
                s = min(s, scale_for(h, w, Budget(server_max_pixels, budget.min_pixels, budget.factor)))
            for k, px in field_heights(it).items():
                rep.measured_fields += 1
                if px * s < min_text_px:
                    rep.small_fields.append((it.id, k, round(px * s, 1)))
        if it.text:
            need += len(it.text) // 4
        if max_model_len and need > max_model_len:
            rep.overflow.append((it.id, need))

    if rep.small_fields:
        n_items = len({i for i, _, _ in rep.small_fields})
        rep.issues.append(f"SMALL_TEXT: {len(rep.small_fields)}/{rep.measured_fields} fields on {n_items} page(s) "
                          f"fall below {min_text_px:g}px tall after resizing; expect misreads on those")
    if rep.server_downscaled:
        rep.issues.append(f"SERVER_RESIZE: {len(rep.server_downscaled)} page(s) exceed the server's max_pixels "
                          f"({server_max_pixels:,}) and will be shrunk again; the budget you tested is not what is served")
    if rep.upscaled:
        rep.issues.append(f"UPSCALED: {len(rep.upscaled)} page(s) are upscaled to reach min_pixels; "
                          "that spends tokens without adding detail")
    if rep.overflow:
        worst = max(n for _, n in rep.overflow)
        rep.issues.append(f"CONTEXT_OVERFLOW: {len(rep.overflow)} request(s) need up to {worst:,} tokens "
                          f"> max_model_len {max_model_len:,}; the server will reject or truncate them")
    return rep
