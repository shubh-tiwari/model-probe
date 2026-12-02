import asyncio

from model_probe.backends import DemoBackend
from model_probe.probes.pareto import Point, mark_frontier, recommend, sweep


def test_frontier_and_recommend():
    pts = [Point(t, t * 784, t, f1, f1, f1, 1, 1, 0) for t, f1 in [(256, 0.5), (512, 0.9), (1024, 0.905), (2048, 0.88)]]
    mark_frontier(pts)
    assert [p.on_frontier for p in pts] == [True, True, True, False]
    assert recommend(pts, 0.01).tokens == 512
    assert recommend(pts, 0.0).tokens == 1024


def test_pareto_on_demo(demo):
    pts = asyncio.run(sweep(demo, DemoBackend(), [256, 1024, 3072]))
    assert pts[0].f1 < pts[1].f1 < pts[2].f1
    assert pts[0].ttft_p50 < pts[2].ttft_p50
