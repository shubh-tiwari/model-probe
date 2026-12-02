import asyncio
import json

from model_probe.backends import DemoBackend
from model_probe.probes.diagnose import diagnose


def test_diagnose_on_demo(demo):
    d = asyncio.run(diagnose(demo, DemoBackend(), 1024))
    assert max(d.stages, key=d.stages.get) == "resolution"
    assert d.stages["schema_order"] >= 1 and d.stages["context"] >= 1 and d.stages["decoder"] >= 1
    assert all(e.endswith("days_until_renewal") for e in d.examples["decoder"])
    assert d.format["free_not_clean_json"] > 0 and d.format["constrained_unparseable"] == 0
    assert d.advice[0].startswith("resolution")
    assert json.dumps(d.to_json())
