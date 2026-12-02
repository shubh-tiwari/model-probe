import asyncio
import copy

from model_probe.backends import DemoBackend
from model_probe.core.vision import Budget
from model_probe.probes.diff import diff
from model_probe.probes.run import load, run_set, save, slice_table, summary


def runs(demo):
    lo = asyncio.run(run_set(demo, DemoBackend(), Budget.from_tokens(1024), label="lo"))
    hi = asyncio.run(run_set(demo, DemoBackend(), Budget.from_tokens(3072), label="hi"))
    return lo, hi


def test_run_file_roundtrip(demo, tmp_path):
    lo, _ = runs(demo)
    save(lo, tmp_path / "lo.json")
    r = load(tmp_path / "lo.json")
    assert r["label"] == "lo" and len(r["items"]) == len(demo.items)
    f = r["items"][0]["fields"]["total"]
    assert set(f) == {"status", "gold", "pred", "slices"}
    t = slice_table(r)
    assert t["all"]["n"] == summary(r)["fields"] and "layout:dense" in t


def test_diff_finds_where_it_broke(demo):
    lo, hi = runs(demo)
    d = diff(hi, lo)
    assert d.slices[0].slice == "all" and d.slices[0].delta < 0
    worst = d.slices[1]
    assert worst.slice in ("layout:dense", "field:small-text") and worst.broke > 0
    assert len(d.broke) > 0 and not d.fixed
    assert all(f.before != f.after for f in d.broke)
    assert d.regressions(0.05)
    assert not diff(lo, copy.deepcopy(lo)).broke


def test_diff_ignores_unmatched_items(demo):
    lo, hi = runs(demo)
    hi["items"] = hi["items"][:-2]
    d = diff(lo, hi)
    assert d.unmatched == 2
