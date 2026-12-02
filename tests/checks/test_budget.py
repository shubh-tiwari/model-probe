from model_probe.checks.budget import check
from model_probe.core.vision import Budget


def test_budget_checks(demo):
    rep = check(demo, Budget.from_tokens(1024), server_max_pixels=Budget.from_tokens(512).max_pixels, max_model_len=2048)
    text = " ".join(rep.issues)
    assert "SMALL_TEXT" in text and "SERVER_RESIZE" in text and "CONTEXT_OVERFLOW" in text
    assert rep.pages == 14 and max(rep.tokens) <= 1024
    assert not check(demo, Budget.from_tokens(4096), min_text_px=4).small_fields
