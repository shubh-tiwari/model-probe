import asyncio

from model_probe.backends import DemoBackend
from model_probe.core.vision import Budget
from model_probe.probes.grammar import grammar_cost


def test_cold_warm_free(demo):
    costs = asyncio.run(grammar_cost(demo, DemoBackend(grammar_compile_ms=200, constrained_overhead_ms=5), Budget.from_tokens(512)))
    assert {c.schema for c in costs} == {"invoice", "id_card", "memo"}
    for c in costs:
        assert round(c.compile_ms) == 200 and round(c.constrained_ms) == 5
