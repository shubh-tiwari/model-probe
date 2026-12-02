from model_probe.core.scoring import normalize, parse_json, score, strict_json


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
