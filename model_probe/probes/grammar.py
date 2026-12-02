"""Cost of structured output on latency: the first constrained request for a schema (the server
compiles the grammar), warm constrained requests, and free-form requests, all on the same item.

Cold is only truly cold the first time a server sees a schema; servers such as vLLM cache
compiled grammars, so run this right after a restart for a clean cold number."""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass

from ..backends import Backend
from ..core.dataset import Dataset
from ..core.runner import build
from ..core.vision import Budget


@dataclass
class GrammarCost:
    schema: str
    cold_ms: float
    warm_ms: float
    free_ms: float

    @property
    def compile_ms(self) -> float:
        return self.cold_ms - self.warm_ms

    @property
    def constrained_ms(self) -> float:
        return self.warm_ms - self.free_ms


async def grammar_cost(ds: Dataset, backend: Backend, budget: Budget | None, repeats: int = 3) -> list[GrammarCost]:
    """Sequential on purpose: concurrency would blur the cold/warm split."""
    seen: dict[str, object] = {}
    for it in ds.items:
        schema = it.schema or ds.schema
        if schema is not None:
            seen.setdefault(json.dumps(schema, sort_keys=True), it)
    out = []
    for key, it in seen.items():
        b = budget if it.image else None
        cold = (await backend.extract(build(ds, it, b, constrained=True))).ttft_ms
        warm = [(await backend.extract(build(ds, it, b, constrained=True))).ttft_ms for _ in range(repeats)]
        free = [(await backend.extract(build(ds, it, b, constrained=False))).ttft_ms for _ in range(repeats)]
        name = it.schema_name or json.loads(key).get("title") or "schema"
        out.append(GrammarCost(name, cold, statistics.median(warm), statistics.median(free)))
    return out
