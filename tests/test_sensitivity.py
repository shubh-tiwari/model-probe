import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from torch import nn  # noqa: E402

from model_probe import sensitivity as S  # noqa: E402


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q_proj, self.v_proj, self.o_proj = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.down_proj = nn.Linear(d, d)

    def forward(self, x):
        return x + self.o_proj(torch.tanh(self.q_proj(x)) * self.v_proj(x)) + 0.01 * self.down_proj(x)


class ToyVLM(nn.Module):
    """Names follow Qwen2-VL: visual.blocks.N.attn.qkv, visual.merger.mlp.N, model.layers.N.*"""

    def __init__(self, d=16, n=6):
        super().__init__()
        self.visual = nn.Module()
        self.visual.blocks = nn.ModuleList([nn.Module() for _ in range(2)])
        for b in self.visual.blocks:
            b.qkv = nn.Linear(d, d)
        self.visual.merger = nn.Module()
        self.visual.merger.mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([Block(d) for _ in range(n)])
        self.lm_head = nn.Linear(d, 5)

    def forward(self, pixels, x, labels):
        v = pixels
        for b in self.visual.blocks:
            v = v + 0.1 * b.qkv(v)
        h = x + self.visual.merger.mlp(v)
        for layer in self.model.layers:
            h = layer(h)
        logits = self.lm_head(h)
        return type("Out", (), {"loss": nn.functional.cross_entropy(logits, labels)})()


@pytest.fixture
def toy():
    torch.manual_seed(0)
    m = ToyVLM()
    batches = [{"pixels": torch.randn(8, 16), "x": torch.randn(8, 16), "labels": torch.randint(0, 5, (8,))} for _ in range(4)]
    return m, batches


def test_components_and_kinds():
    assert S.component_of("visual.merger.mlp.0") == "projector"
    assert S.component_of("visual.blocks.3.attn.qkv") == "vision"
    assert S.component_of("model.language_model.layers.2.self_attn.q_proj") == "lm"
    assert S.kind_of("visual.merger.mlp.0") == "mlp.0"


def test_stats_and_plan(toy):
    model, batches = toy
    stats = S.module_stats(model, batches)
    names = {s.name for s in stats}
    assert "lm_head" not in names and "visual.merger.mlp.0" in names
    assert all(s.rel_grad > 0 for s in stats)
    plan = S.plan(stats, coverage=0.8)
    rx = re.compile(plan.lora_config["target_modules"])
    matched = [n for n in names if rx.fullmatch(n)]
    assert matched and all(n.startswith("model.layers.") for n in matched)
    assert plan.matched_modules == len(matched)
    assert S.non_linear_matches(model, plan.lora_config["target_modules"]) == []
    assert 8 <= plan.lora_config["r"] <= 64 and plan.lora_config["lora_alpha"] == 2 * plan.lora_config["r"]
    assert "LoraConfig(" in plan.snippet()


def test_diagnosis_steers_plan(toy):
    model, batches = toy
    stats = S.module_stats(model, batches)
    plan = S.plan(stats, {"shares": {"layout": 0.4, "resolution": 0.55}})
    assert any(c.startswith("vision:") for c in plan.chosen)
    assert plan.lora_config["modules_to_save"] == ["merger"]
    assert any("resolution" in n for n in plan.notes)
    rx = re.compile(plan.lora_config["target_modules"])
    assert any(rx.fullmatch(s.name) for s in stats if s.component == "vision")
    assert not any(rx.fullmatch(s.name) for s in stats if s.component == "projector")


def test_layer_focus():
    ms = [S.ModuleStat(f"model.layers.{i}.q_proj", "lm", "q_proj", i, 1, rel_grad=10.0 if i >= 4 else 0.1) for i in range(8)]
    assert S._focus_layers(ms, 0.75) == [4, 5, 6, 7]
    flat = [S.ModuleStat(f"model.layers.{i}.q_proj", "lm", "q_proj", i, 1, rel_grad=1.0) for i in range(8)]
    assert S._focus_layers(flat, 0.75) is None


def test_verify_restores_base(toy):
    model, batches = toy
    stats = S.module_stats(model, batches)
    plan = S.plan(stats)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    res = S.verify(model, {"recommended": plan.lora_config, **S.baselines(stats, 8)}, batches[:3], batches[3:], steps=5)
    assert set(res) == {"base", "recommended", "q_proj+v_proj", "all-linear"}
    assert res["all-linear"]["trainable"] > res["q_proj+v_proj"]["trainable"] > 0
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_smart_resize_matches_transformers():
    import random

    tf = pytest.importorskip("transformers.models.qwen2_vl.image_processing_qwen2_vl")
    from model_probe.vision import Budget, smart_resize

    rng = random.Random(0)
    for _ in range(500):
        h, w = rng.randint(30, 5000), rng.randint(30, 5000)
        if max(h, w) / min(h, w) > 200:
            continue
        b = Budget.from_tokens(rng.choice([64, 256, 1024, 1280, 4096]))
        assert tf.smart_resize(h, w, 28, b.min_pixels, b.max_pixels) == smart_resize(h, w, b)
