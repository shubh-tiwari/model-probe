from model_probe.core.slices import field_slices, item_slices, schema_node, small_text_fields
from model_probe.core.vision import Budget

SCHEMA = {"type": "object", "required": ["total", "items"], "properties": {
    "total": {"type": "number"}, "note": {"type": "string"},
    "items": {"type": "array", "items": {"type": "object", "required": ["amount"],
                                         "properties": {"amount": {"type": "number"}, "sku": {"type": "string"}}}},
    "addr": {"type": "object", "properties": {"geo": {"type": "object", "properties": {"lat": {"type": "number"}}}}}}}


def test_schema_node_required():
    assert schema_node(SCHEMA, "total")[1] is True
    assert schema_node(SCHEMA, "note")[1] is False
    assert schema_node(SCHEMA, "items.3.amount") == ({"type": "number"}, True)
    assert schema_node(SCHEMA, "items.0.sku")[1] is False


def test_field_slices():
    assert field_slices("total", 10.5, SCHEMA) == ["field:numeric"]
    assert set(field_slices("items.2.sku", "A1", SCHEMA)) == {"field:in-array", "field:optional"}
    assert "field:date" in field_slices("note", "05/03/2026", SCHEMA)
    assert "field:nested" in field_slices("addr.geo.lat", 1.0, SCHEMA)
    assert field_slices("total", 1, SCHEMA, small={"total"})[0] == "field:small-text"


def test_item_slices_on_demo(demo):
    inv = next(it for it in demo.items if it.meta.get("rows", 0) >= 15)
    s = item_slices(inv, Budget.from_tokens(1024))
    assert {"kind:image", "doc:invoice", "layout:dense", "text:small"} <= set(s)
    assert "text:small" not in item_slices(inv, Budget.from_tokens(16384))
    assert small_text_fields(inv, Budget.from_tokens(1024)) and not small_text_fields(inv, None)
    memo = next(it for it in demo.items if it.text and len(it.text) > 6000)
    assert "context:long" in item_slices(memo)
