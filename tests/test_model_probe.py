import asyncio
import json

import httpx
import pytest
from PIL import Image

from model_probe.backends import DemoBackend, OpenAICompatBackend, Request
from model_probe.budget import check
from model_probe.cli import main
from model_probe.data import Item, load_dataset, normalize, parse_json, score, strict_json
from model_probe.demo import write_demo
from model_probe.diagnose import diagnose
from model_probe.pareto import Point, mark_frontier, recommend, sweep
from model_probe.schema_lint import lint, ordering_traps, unwrap
from model_probe.vision import Budget, crop_to, resize_to_budget, smart_resize, visual_tokens


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    return load_dataset(write_demo(tmp_path_factory.mktemp("demo")))


# --------------------------------------------------------------------------- vision


def test_smart_resize_matches_qwen_rule():
    assert smart_resize(1000, 1000, Budget(12845056)) == (1008, 1008)
    assert smart_resize(1000, 1000, Budget.from_tokens(1024)) == (896, 896)
    assert visual_tokens(1000, 1000, Budget.from_tokens(1000)) == 961
    assert smart_resize(10, 10, Budget(10**7)) == (56, 56)  # raised to min_pixels
    h, w = smart_resize(1754, 1240, Budget.from_tokens(1024))
    assert h % 28 == w % 28 == 0 and h * w <= 1024 * 28 * 28
    assert smart_resize(1000, 1000, Budget.from_tokens(1024, factor=32))[0] % 32 == 0


def test_resize_and_crop():
    img = Image.new("RGB", (1240, 1754), "white")
    out = resize_to_budget(img, Budget.from_tokens(256))
    assert (out.height // 28) * (out.width // 28) <= 256
    crop, box = crop_to(img, [100, 100, 300, 120])
    assert crop.width < img.width and box[0] > 0


# --------------------------------------------------------------------------- scoring


def test_normalize_and_score():
    assert normalize("₹1,234.50") == normalize(1234.5) == "1234.50"
    assert normalize("05/03/2026") == normalize("2026-03-05")
    assert normalize("  Blue   Lotus ") == "blue lotus"
    s = score({"a": "x", "items": [{"v": 1}, {"v": 3}], "extra": 1}, {"a": "X", "items": [{"v": 1}, {"v": 2}], "b": "y"})
    assert s.correct == ["a", "items.0.v"] and s.wrong == ["items.1.v"] and s.missing == ["b"] and s.extra == ["extra"]
    assert 0 < s.f1 < 1
    assert score(None, {"a": 1}).recall == 0


def test_parse_json_tolerance():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": 1} hope that helps') == {"a": 1}
    assert parse_json('{"a": 1,}') is None
    assert strict_json('{"a": 1}') and not strict_json('x {"a": 1}')


# --------------------------------------------------------------------------- lint


def codes(doc):
    return {i.code for i in lint(doc)}


def test_ordering_trap_found_and_fixed():
    bad = {"type": "object", "properties": {"total": {"type": "number"},
                                            "line_items": {"type": "array", "items": {"type": "object"}}}}
    assert "ORDER_TOTAL" in codes(bad)
    good = {"type": "object", "properties": dict(reversed(list(bad["properties"].items())))}
    assert "ORDER_TOTAL" not in codes(good)
    assert ordering_traps(bad)[0].array_field == "line_items"


def test_lint_rules():
    doc = {"type": "object", "required": ["a", "ghost"], "properties": {
        "a": {"type": "string", "enum": ["Paid", "paid", "x", "other", "unknown"]},
        "data": {"type": "string"},
        "issue_date": {"type": "string"},
        "amount": {"type": "string"},
        "answer": {"type": "string"}, "reasoning": {"type": "string"},
        "l1": {"type": "object", "properties": {"l2": {"type": "object", "properties": {
            "l3": {"type": "object", "properties": {"v": {"type": "string"}}}}}}},
    }}
    c = codes(doc)
    for code in ("REQUIRED_UNKNOWN", "ENUM_DUPLICATE", "ENUM_CRYPTIC", "ENUM_CATCHALL", "VAGUE_NAME", "DATE_FORMAT",
                 "AMOUNT_AS_STRING", "ORDER_REASONING", "DEEP_NESTING", "OPEN_OBJECT"):
        assert code in c, code


def test_lint_tools_and_refs():
    schema = {"type": "object", "$defs": {"Item": {"type": "object", "properties": {"amount": {"type": "number"}}}},
              "properties": {"grand_total": {"type": "number"},
                             "items": {"type": "array", "items": {"$ref": "#/$defs/Item"}}}}
    assert len(unwrap([{"type": "function", "function": {"name": "f", "parameters": schema}},
                       {"name": "g", "input_schema": schema}])) == 2
    issues = lint({"name": "g", "input_schema": schema})
    assert any(i.code == "ORDER_TOTAL" and i.path.startswith("g:") for i in issues)


def test_demo_schemas(demo):
    root = demo.root / "schemas"
    assert {i.code for i in lint(json.loads((root / "invoice.json").read_text()))} == {"ORDER_TOTAL"}
    assert lint(json.loads((root / "id_card.json").read_text())) == []


# --------------------------------------------------------------------------- budget / pareto / diagnose


def test_budget_checks(demo):
    rep = check(demo, Budget.from_tokens(1024), server_max_pixels=Budget.from_tokens(512).max_pixels, max_model_len=2048)
    text = " ".join(rep.issues)
    assert "SMALL_TEXT" in text and "SERVER_RESIZE" in text and "CONTEXT_OVERFLOW" in text
    assert rep.pages == 14 and max(rep.tokens) <= 1024
    assert not check(demo, Budget.from_tokens(4096), min_text_px=4).small_fields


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


def test_diagnose_on_demo(demo):
    d = asyncio.run(diagnose(demo, DemoBackend(), 1024))
    assert max(d.stages, key=d.stages.get) == "resolution"
    assert d.stages["schema_order"] >= 1 and d.stages["context"] >= 1 and d.stages["decoder"] >= 1
    assert all(e.endswith("days_until_renewal") for e in d.examples["decoder"])
    assert d.format["free_not_clean_json"] > 0 and d.format["constrained_unparseable"] == 0
    assert d.advice[0].startswith("resolution")
    assert json.dumps(d.to_json())


# --------------------------------------------------------------------------- endpoint backend


def test_openai_backend_streams_and_constrains():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.clear()
        seen.update(json.loads(request.content))
        chunks = [{"choices": [{"delta": {"content": '{"a": '}}]}, {"choices": [{"delta": {"content": '"x"}'}}]},
                  {"choices": [], "usage": {"prompt_tokens": 321}}]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    be = OpenAICompatBackend("http://x/v1", "m", transport=httpx.MockTransport(handler))
    req = Request(item=Item("1", {"a": "x"}), prompt="p", schema={"type": "object"},
                  image=Image.new("RGB", (56, 56)))
    rep = asyncio.run(be.extract(req))
    assert rep.text == '{"a": "x"}' and rep.prompt_tokens == 321 and rep.ttft_ms <= rep.total_ms
    assert seen["response_format"]["type"] == "json_schema" and seen["temperature"] == 0
    assert seen["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    req.constrained = False
    asyncio.run(be.extract(req))
    assert "response_format" not in seen


# --------------------------------------------------------------------------- CLI


def test_cli_lint_exit_codes(demo, capsys):
    with pytest.raises(SystemExit) as e:
        main(["lint", str(demo.root / "schemas" / "invoice.json")])
    assert e.value.code == 1 and "ORDER_TOTAL" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        main(["lint", str(demo.root / "schemas" / "id_card.json")])
    assert e.value.code == 0


def test_cli_diagnose_writes_json(demo, tmp_path, capsys):
    out = tmp_path / "d.json"
    with pytest.raises(SystemExit):
        main(["diagnose", str(demo.root), "--out", str(out)])
    assert json.loads(out.read_text())["shares"]["resolution"] > 0.5
    assert "toy reader" in capsys.readouterr().out
