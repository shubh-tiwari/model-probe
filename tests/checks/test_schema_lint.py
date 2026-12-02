import json

from model_probe.checks.schema_lint import lint, ordering_traps, unwrap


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
