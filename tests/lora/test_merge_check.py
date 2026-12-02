import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")

MODEL = "hf-internal-testing/tiny-random-Qwen2VLForConditionalGeneration"


@pytest.fixture(scope="module")
def adapter(tmp_path_factory):
    tf = pytest.importorskip("transformers")
    try:
        m = tf.AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.float32)
    except Exception as e:  # offline / not cached
        pytest.skip(f"tiny model unavailable: {e}")
    torch.manual_seed(0)
    pm = peft.get_peft_model(m, peft.LoraConfig(r=4, target_modules=["q_proj", "v_proj"], init_lora_weights=False))
    path = tmp_path_factory.mktemp("adapter")
    pm.save_pretrained(path)
    return path


def test_merge_matches_adapter_and_int8_drifts(demo, adapter):
    from model_probe.core.dataset import Dataset
    from model_probe.core.vision import Budget
    from model_probe.lora.merge_check import merge_check

    ds = Dataset(demo.root, [it for it in demo.items if it.image][:2], demo.schema)
    vs = merge_check(MODEL, str(adapter), ds, Budget.from_tokens(128), quantize="int8",
                     max_new_tokens=4, device="cpu", dtype="float32")
    names = [v.name for v in vs]
    assert names == ["adapter", "merged", "merged-int8"]
    adapter_v, merged, q = vs
    assert merged.tokens.top1_agree == 1.0 and merged.tokens.kl < 1e-5
    assert q.tokens.kl > merged.tokens.kl
    assert merged.diff_vs_adapter is not None and len(merged.run["items"]) == 2
