"""Visual-token budget vs field accuracy and TTFT. Finds the smallest budget that holds accuracy."""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from ..backends import Backend
from ..core.dataset import Dataset
from ..core.scoring import FieldScore
from ..core.runner import build, pct, run
from ..core.vision import Budget

DEFAULT_TOKENS = [256, 512, 768, 1024, 1536, 2048, 3072, 4096]


@dataclass
class Point:
    tokens: int              # max visual tokens allowed (max_pixels / factor^2)
    max_pixels: int
    mean_visual_tokens: float
    f1: float
    precision: float
    recall: float
    ttft_p50: float
    ttft_p95: float
    invalid_json: float
    on_frontier: bool = False


async def sweep(ds: Dataset, backend: Backend, token_budgets: list[int] | None = None, factor: int = 28,
                constrained: bool = True) -> list[Point]:
    items = [it for it in ds.items if it.image]
    if not items:
        raise SystemExit("pareto needs image items (text items have no visual budget to sweep)")
    points = []
    for t in sorted(token_budgets or DEFAULT_TOKENS):
        b = Budget.from_tokens(t, factor)
        res = await run(backend, [("base", build(ds, it, b, constrained)) for it in items])
        total = FieldScore()
        for r in res:
            total += r.score
        ttfts = [r.reply.ttft_ms for r in res]
        points.append(Point(t, b.max_pixels,
                            statistics.mean(r.reply.visual_tokens or 0 for r in res),
                            total.f1, total.precision, total.recall,
                            pct(ttfts, 0.5), pct(ttfts, 0.95),
                            sum(r.pred is None for r in res) / len(res)))
    mark_frontier(points)
    return points


def mark_frontier(points: list[Point]) -> None:
    """A point is on the frontier if no other point is at least as accurate with fewer tokens."""
    for p in points:
        p.on_frontier = not any(
            q is not p and q.mean_visual_tokens <= p.mean_visual_tokens and q.f1 >= p.f1
            and (q.mean_visual_tokens < p.mean_visual_tokens or q.f1 > p.f1)
            for q in points)


def recommend(points: list[Point], tolerance: float = 0.01) -> Point:
    """Smallest budget whose F1 is within `tolerance` of the best F1 seen."""
    best = max(p.f1 for p in points)
    return min((p for p in points if p.f1 >= best - tolerance), key=lambda p: p.mean_visual_tokens)
