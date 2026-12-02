from PIL import Image
import pytest

from model_probe.core.vision import Budget, crop_to, resize_to_budget, smart_resize, visual_tokens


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


def test_smart_resize_matches_transformers():
    import random

    tf = pytest.importorskip("transformers.models.qwen2_vl.image_processing_qwen2_vl")

    rng = random.Random(0)
    for _ in range(500):
        h, w = rng.randint(30, 5000), rng.randint(30, 5000)
        if max(h, w) / min(h, w) > 200:
            continue
        b = Budget.from_tokens(rng.choice([64, 256, 1024, 1280, 4096]))
        assert tf.smart_resize(h, w, 28, b.min_pixels, b.max_pixels) == smart_resize(h, w, b)
