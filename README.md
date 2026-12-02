# model-probe

**Find where a VLM or LLM loses accuracy, which LoRA modules to adapt, and the smallest token budget that still holds accuracy.**

When fine-tuning a small model for document extraction, people usually guess at three things:

- **LoRA targets.** "all-linear", or `q_proj`/`v_proj` because that's the default.
- **Resolution.** `max_pixels` copied from a model card.
- **Schema.** Whatever the first draft was.

model-probe runs a small calibration set (50–100 documents) through your model and tells you which of these is actually costing accuracy.

```mermaid
flowchart LR
    D([calibration set]) --> L[lint<br/>schema order, enums, nesting]
    D --> P[pareto<br/>visual tokens vs F1 and TTFT]
    D --> X{diagnose<br/>re-ask each wrong field}
    X -->|free decoding fixes it| S[schema order]
    X -->|4x pixels fix it| R[resolution]
    X -->|crop fixes it| Y[layout / projector]
    X -->|trimmed context fixes it| C[buried context]
    X -->|nothing fixes it| M[decoder]
    S & R & Y & C & M --> Q[lora-plan<br/>gradient sensitivity → LoraConfig]
    classDef input fill:#f1f5f9,stroke:#64748b,color:#0f172a
    classDef tool fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    classDef probe fill:#e0e7ff,stroke:#4f46e5,color:#312e81
    classDef fix fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef train fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    class D input
    class L,P tool
    class X probe
    class S,R,Y,C fix
    class M,Q train
    linkStyle default stroke:#94a3b8,stroke-width:1.5px
```

- **`lint`** checks the schema statically and needs no model. It flags:
  - a `total` that comes before `line_items`. Constrained decoders emit keys in schema order, so the model commits to the total before it has read the items.
  - a `reasoning` field placed after the answer, where it can't influence it.
  - enums that overlap or differ only in case.
  - deep nesting, and dates or amounts with no format.
- **`budget`** works out the visual tokens per page and which fields fall below ~8 px tall after the resize. It also catches a server `max_pixels` that would resize again, and requests that won't fit `max_model_len`.
- **`pareto`** sweeps `max_pixels` against field-level F1 and TTFT, then picks the smallest budget within tolerance of the best F1.
- **`diagnose`** re-asks every field the model gets wrong under targeted changes and attributes the failure to whichever change fixes it. It also measures:
  - format failures: free-form replies that aren't clean JSON;
  - what structured output costs in TTFT: grammar compile on the first request for a schema, then constrained vs free.
- **`lora-plan`** measures the relative gradient norm and gradient stable rank for every `nn.Linear` on your data. It uses these, together with the diagnosis, to:
  - choose which module kinds and layers to adapt;
  - size `r`;
  - decide whether to train the projector fully.

  `--verify` short-trains three configs (the recommendation, `q_proj`+`v_proj`, and all-linear) and compares held-out loss, so the advice comes with evidence.

**Before you ship a checkpoint**

- **`run`** scores one checkpoint and saves every field's outcome. Each field is tagged with slices: document type, dense layout, small text after resizing, long context, numeric, date, inside an array, optional, plus your own `meta.tags`.
- **`diff`** compares two runs slice by slice and lists the fields that flipped, e.g. `line_items.3.amount 1806.05 → 1306.05`. Two checkpoints with the same overall score can fail in different places, and this shows where. It exits 1 when a slice drops, so it can gate CI.
- **`merge-check`** compares the adapter as trained against `merge_and_unload()`, an optional int8 copy, and any other checkpoint such as your FP8 or AWQ export. It reports gold-token NLL, top-1 agreement and KL against the adapter, plus a field-level `diff` of greedy outputs.
- **`sample`** picks a stratified 50–200 item probe set from a large dataset. Every slice bucket is represented, and items a previous run failed are preferred. This lets `diagnose`, `pareto` and `lora-plan` finish in minutes.

## Quickstart

```bash
alias model-probe="uvx --from git+https://github.com/shubh-tiwari/model-probe model-probe"
model-probe demo probe-demo                    # synthetic invoices, ID-like pages, long memos
model-probe lint probe-demo/schemas/*.json
model-probe diagnose probe-demo --backend demo
```

Against your own model, any OpenAI-compatible server works (vLLM, SGLang, llama.cpp):

```bash
vllm serve Qwen/Qwen2.5-VL-3B-Instruct
model-probe pareto   my-set --backend http://localhost:8000/v1 --model Qwen/Qwen2.5-VL-3B-Instruct
model-probe diagnose my-set --backend http://localhost:8000/v1 --model Qwen/Qwen2.5-VL-3B-Instruct --tokens 1024 --out diag.json
uv add "model-probe[torch] @ git+https://github.com/shubh-tiwari/model-probe"
model-probe lora-plan my-set --model Qwen/Qwen2.5-VL-3B-Instruct --diagnosis diag.json --verify

model-probe run  my-set --backend http://localhost:8000/v1 --model ckpt-a --out a.json
model-probe run  my-set --backend http://localhost:8000/v1 --model ckpt-b --out b.json
model-probe diff a.json b.json
model-probe merge-check my-set --model Qwen/Qwen2.5-VL-3B-Instruct --adapter ./lora --quantize int8
```

The `demo` backend is a toy reader, there only so the commands can be tried without a GPU.

## Dataset format

Put an `items.jsonl` in a directory, with a `schema.json` (or a `schema` path on each item):

```json
{"id": "inv_01", "image": "images/inv_01.png", "gold": {"total": 1180.0, "line_items": [...]},
 "bboxes": {"total": [980, 1420, 1110, 1446]}}
{"id": "memo_01", "text": "...long context...", "gold": {"renewal_date": "2027-03-14"},
 "evidence": {"renewal_date": "renews on 14 March 2027"}}
```

`bboxes` (in pixels) and `evidence` (substrings of `text`) are optional. They enable the crop and trim checks in `diagnose`.

## Layout

```
model_probe/
  core/       dataset, scoring, slices, visual-token math, request runner
  backends/   OpenAI-compatible endpoint, demo reader
  checks/     lint, budget                 (no model)
  probes/     pareto, diagnose, run, diff, sample, grammar
  lora/       lora-plan, merge-check       (torch extra)
  synthetic/  demo dataset
```

## Dev

```bash
uv sync --all-extras && uv run pytest -q
```
