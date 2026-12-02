import asyncio

from model_probe.backends import DemoBackend
from model_probe.core.dataset import load_dataset
from model_probe.core.vision import Budget
from model_probe.probes.run import run_set
from model_probe.probes.sample import stratify, write_subset


def test_every_bucket_covered(demo):
    items, buckets = stratify(demo, 8, Budget.from_tokens(1024))
    assert len(items) == 8 and len({it.id for it in items}) == 8
    assert all(chosen >= 1 for _, chosen in buckets.values())
    assert sum(c for _, c in buckets.values()) == 8
    assert stratify(demo, 8, Budget.from_tokens(1024))[0] == items  # deterministic


def test_prefers_failing_items(demo):
    run = asyncio.run(run_set(demo, DemoBackend(), Budget.from_tokens(1024)))
    failing = {it["id"] for it in run["items"] if any(f["status"] != "correct" for f in it["fields"].values())}
    items, _ = stratify(demo, 6, Budget.from_tokens(1024), run, hard_share=1.0)
    assert sum(it.id in failing for it in items) >= 5


def test_subset_is_a_dataset(demo, tmp_path):
    items, _ = stratify(demo, 5, Budget.from_tokens(1024))
    sub = load_dataset(write_subset(demo, items, tmp_path / "sub"))
    assert [it.id for it in sub.items] == [it.id for it in items]
    assert all(it.image is None or it.image.exists() for it in sub.items)
    assert all(it.schema for it in sub.items)
    assert len(stratify(demo, 999)[0]) == len(demo.items)
