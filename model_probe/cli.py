from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from .core.vision import FACTORS, Budget


def _table(rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = []
    for n, r in enumerate(rows):
        lines.append("  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths))))
        if n == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def _factor(a) -> int:
    return a.factor or FACTORS[a.family]


def _backend(a):
    from .backends import make_backend
    extra = json.loads(a.extra_body) if getattr(a, "extra_body", None) else None
    key = a.api_key or os.environ.get("MODEL_PROBE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    return make_backend(a.backend, a.model, key, a.concurrency, extra)


def _write(path: str | None, obj) -> None:
    if path:
        Path(path).write_text(json.dumps(obj, indent=2) + "\n")
        print(f"\nwrote {path}")


# --------------------------------------------------------------------------- commands


def cmd_demo(a) -> int:
    from .synthetic.generate import write_demo
    out = write_demo(a.out)
    print(f"wrote a synthetic calibration set to {out}/ (invoices, ID-card-like pages, long memos)")
    print(f"try:  model-probe lint {out}/schemas/invoice.json")
    print(f"      model-probe diagnose {out} --backend demo")
    return 0


def cmd_lint(a) -> int:
    from .checks.schema_lint import lint, token_estimate, unwrap
    worst = 0
    for f in a.files:
        doc = json.loads(Path(f).read_text())
        issues = lint(doc, a.max_depth)
        keys = sum(token_estimate(s)["key_tokens_per_fill"] for _, s in unwrap(doc))
        print(f"{f}  (~{keys} output tokens of keys per fill)")
        for i in issues:
            print("  " + str(i).replace("\n", "\n  "))
        if not issues:
            print("  ok")
        worst = max([worst] + [2 if i.severity == "error" else 1 if i.severity == "warn" and a.strict else 0 for i in issues])
    return 1 if worst else 0


def cmd_budget(a) -> int:
    from .checks.budget import check
    from .core.dataset import load_dataset
    ds = load_dataset(a.data, a.schema)
    f = _factor(a)
    b = Budget(a.max_pixels, factor=f) if a.max_pixels else Budget.from_tokens(a.tokens, f)
    rep = check(ds, b, a.server_max_pixels, a.max_model_len, a.prompt_tokens, a.max_output_tokens, a.min_text_px)
    print(f"budget: max_pixels={b.max_pixels:,} (≤{b.max_tokens:,} visual tokens, {f}px per token side)")
    if rep.pages:
        print(f"pages: {rep.pages}, visual tokens mean {rep.mean_tokens:,.0f}, max {max(rep.tokens):,}")
    for i in rep.issues:
        print(f"  ✖ {i}")
    for item, fld, px in rep.small_fields[:8]:
        print(f"      {item}:{fld} → {px}px")
    if not rep.issues:
        print("  ✔ no serving issues found")
    return 1 if rep.issues else 0


def cmd_pareto(a) -> int:
    from .core.dataset import load_dataset
    from .probes.pareto import recommend, sweep
    ds = load_dataset(a.data, a.schema)
    tokens = [int(x) for x in a.tokens.split(",")] if a.tokens else None
    f = _factor(a)
    pts = asyncio.run(sweep(ds, _backend(a), tokens, f, constrained=not a.free))
    best = recommend(pts, a.tolerance)
    rows = [["max tokens", "max_pixels", "mean tokens", "field F1", "recall", "TTFT p50", "TTFT p95", "bad JSON", ""]]
    for p in pts:
        rows.append([str(p.tokens), f"{p.max_pixels:,}", f"{p.mean_visual_tokens:,.0f}", f"{p.f1:.3f}", f"{p.recall:.3f}",
                     f"{p.ttft_p50:,.0f} ms", f"{p.ttft_p95:,.0f} ms", f"{p.invalid_json:.0%}",
                     ("◆ " if p.on_frontier else "  ") + ("← pick" if p is best else "")])
    print(f"{ds.root} · backend {a.backend}{' (toy reader, not a model)' if a.backend == 'demo' else ''}\n")
    print(_table(rows))
    print(f"\n◆ = Pareto frontier. Smallest budget within {a.tolerance:.3f} F1 of the best: "
          f"max_pixels={best.max_pixels:,} (min_pixels={Budget.from_tokens(best.tokens, f).min_pixels:,})")
    _write(a.json, {"points": [p.__dict__ for p in pts], "recommended": best.__dict__})
    return 0


def cmd_diagnose(a) -> int:
    from .core.dataset import load_dataset
    from .probes.diagnose import STAGES, diagnose
    ds = load_dataset(a.data, a.schema)
    backend = _backend(a)
    grammar = []
    if not a.no_grammar:  # before diagnose, so the first constrained call per schema is still cold
        from .probes.grammar import grammar_cost
        grammar = asyncio.run(grammar_cost(ds, backend, Budget.from_tokens(a.tokens, _factor(a))))
    d = asyncio.run(diagnose(ds, backend, a.tokens, _factor(a), a.hires_mult, a.max_probes))
    print(f"{ds.root} · backend {a.backend}{' (toy reader, not a model)' if a.backend == 'demo' else ''}"
          f" · {len(ds.items)} items · {d.fields_total} fields")
    print(f"at {a.tokens} visual tokens: field F1 {d.base['f1']:.3f} (precision {d.base['precision']:.3f}, recall {d.base['recall']:.3f})\n")
    rows = [["stage", "failures", "share", "examples"]]
    for s in STAGES:
        if d.stages.get(s):
            share = "-" if s == "unprobed" else f"{d.share(s):.0%}"
            rows.append([s, str(d.stages[s]), share, ", ".join(d.examples.get(s, [])[:3])])
    if len(rows) > 1:
        print(_table(rows))
    else:
        print("no failing fields")
    print(f"\nformat: {d.format['free_not_clean_json']:.0%} of free-form replies not clean JSON, "
          f"{d.format['free_unparseable']:.0%} unparseable; constrained unparseable {d.format['constrained_unparseable']:.0%}")
    if d.advice:
        print("\nwhat to do:")
        for line in d.advice:
            print(f"  • {line}")
    if grammar:
        print("\nstructured-output latency (TTFT, sequential):")
        rows = [["schema", "cold", "warm", "free", "grammar compile", "constrained cost"]]
        for g in grammar:
            rows.append([g.schema, f"{g.cold_ms:,.0f} ms", f"{g.warm_ms:,.0f} ms", f"{g.free_ms:,.0f} ms",
                         f"{g.compile_ms:+,.0f} ms", f"{g.constrained_ms:+,.0f} ms"])
        print(_table(rows))
    out = d.to_json()
    out["grammar"] = [{**g.__dict__, "compile_ms": g.compile_ms, "constrained_ms": g.constrained_ms} for g in grammar]
    _write(a.out, out)
    return 0


def _label(a) -> str:
    return a.label or (a.model or a.backend).rstrip("/").rsplit("/", 1)[-1]


def cmd_run(a) -> int:
    from .core.dataset import load_dataset
    from .probes.run import run_set, save, slice_table, summary
    ds = load_dataset(a.data, a.schema)
    b = Budget.from_tokens(a.tokens, _factor(a))
    r = asyncio.run(run_set(ds, _backend(a), b, not a.free, _label(a), {"model": a.model}))
    save(r, a.out)
    s = summary(r)
    print(f"{r['label']}: field accuracy {s['accuracy']:.3f} on {s['fields']} fields, valid JSON {s['valid_json']:.0%}, "
          f"TTFT p50 {s['ttft_p50']:,.0f} ms\n")
    rows = [["slice", "fields", "accuracy"]]
    for name, t in slice_table(r).items():
        rows.append([name, str(t["n"]), f"{t['accuracy']:.3f}"])
    print(_table(rows))
    print(f"\nwrote {a.out}")
    return 0


def _print_diff(d, top: int = 8) -> None:
    sa, sb = d.summary_a, d.summary_b
    print(f"{d.a} → {d.b}: accuracy {sa['accuracy']:.3f} → {sb['accuracy']:.3f} ({sb['accuracy'] - sa['accuracy']:+.3f}), "
          f"valid JSON {sa['valid_json']:.0%} → {sb['valid_json']:.0%}, {len(d.broke)} broke, {len(d.fixed)} fixed\n")
    rows = [["slice", "fields", d.a[:18], d.b[:18], "delta", "broke", "fixed"]]
    for r in d.slices:
        rows.append([r.slice, str(r.n), f"{r.before:.3f}", f"{r.after:.3f}", f"{r.delta:+.3f}", str(r.broke), str(r.fixed)])
    print(_table(rows))
    if d.broke:
        print(f"\nbroke (first {min(top, len(d.broke))}):")
        for f in d.broke[:top]:
            print(f"  {f.item}:{f.field}  gold {f.gold!r}  {f.before!r} → {f.after!r}")
    if d.unmatched:
        print(f"\n{d.unmatched} item(s) present in only one run were ignored")


def cmd_diff(a) -> int:
    from .probes.diff import diff
    from .probes.run import load
    d = diff(load(a.a), load(a.b))
    _print_diff(d, a.top)
    _write(a.json, d.to_json())
    bad = d.regressions(a.fail_under, a.min_fields)
    if bad:
        print(f"\n✖ {len(bad)} slice(s) dropped by ≥{a.fail_under:.3f}: " + ", ".join(r.slice for r in bad))
        return 1
    return 0


def cmd_sample(a) -> int:
    from .core.dataset import load_dataset
    from .probes.run import load
    from .probes.sample import stratify, write_subset
    ds = load_dataset(a.data, a.schema)
    run_file = load(a.run) if a.run else None
    items, buckets = stratify(ds, a.n, Budget.from_tokens(a.tokens, _factor(a)), run_file, a.hard, a.seed)
    out = write_subset(ds, items, a.out, a.copy)
    rows = [["bucket", "available", "chosen"]]
    for k, (n_all, n_pick) in buckets.items():
        rows.append([k, str(n_all), str(n_pick)])
    print(_table(rows))
    hard = sum(1 for it in items if run_file and any(
        x["id"] == it.id and any(f["status"] != "correct" for f in x["fields"].values()) for x in run_file["items"]))
    print(f"\n{len(items)} of {len(ds.items)} items → {out}/" + (f" ({hard} with failures in {a.run})" if run_file else ""))
    return 0


def cmd_merge_check(a) -> int:
    try:
        from .lora.merge_check import merge_check
    except ImportError as e:
        raise SystemExit(f"merge-check needs the torch extra ({e})")
    from .core.dataset import load_dataset
    from .probes.run import save
    ds = load_dataset(a.data, a.schema)
    b = Budget.from_tokens(a.tokens, _factor(a)) if a.tokens else None
    vs = merge_check(a.model, a.adapter, ds, b, a.quantize, a.compare, a.max_new_tokens, a.limit, a.device, a.dtype)
    rows = [["variant", "gold NLL", "top-1 agree", "mean KL", "max KL", "field acc", "valid JSON"]]
    from .probes.run import summary
    for v in vs:
        s = summary(v.run)
        rows.append([v.name, f"{v.tokens.nll:.4f}", f"{v.tokens.top1_agree:.1%}", f"{v.tokens.kl:.2e}",
                     f"{v.tokens.max_kl:.2e}", f"{s['accuracy']:.3f}", f"{s['valid_json']:.0%}"])
    print(f"{a.model} + {a.adapter} · {len(vs[0].run['items'])} items\n")
    print(_table(rows))
    for v in vs[1:]:
        print(f"\n— adapter vs {v.name}")
        _print_diff(v.diff_vs_adapter, a.top)
        for n in v.notes:
            print(f"  note: {n}")
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        for v in vs:
            save(v.run, Path(a.out) / f"{v.name.replace(':', '_').replace('/', '_')}.json")
        print(f"\nrun files in {a.out}/ (compare any two with `model-probe diff`)")
    return 0


def cmd_lora_plan(a) -> int:
    try:
        from .lora import hf, sensitivity
    except ImportError as e:
        raise SystemExit(f"lora-plan needs the torch extra: uv add 'model-probe[torch]' ({e})")
    from .core.dataset import load_dataset
    ds = load_dataset(a.data, a.schema)
    diagnosis = json.loads(Path(a.diagnosis).read_text()) if a.diagnosis else None
    model, processor = hf.load(a.model, a.device, a.dtype)
    device = next(model.parameters()).device
    b = Budget.from_tokens(a.tokens, _factor(a)) if a.tokens else None
    data = hf.batches(ds, processor, b, device, a.limit)
    split = max(1, len(data) // 5)
    held_out, train = data[:split], data[split:] or data
    stats = sensitivity.module_stats(model, train)
    plan = sensitivity.plan(stats, diagnosis, a.coverage)
    bad = sensitivity.non_linear_matches(model, plan.lora_config["target_modules"])
    if bad:
        plan.notes.append(f"target regex also matches non-Linear modules {bad[:3]}; narrow it before training")

    rows = [["component", "kind", "modules", "mean rel grad", "share", "stable rank"]]
    total = sum(g.mass for g in plan.groups) or 1
    for g in plan.groups[:14]:
        mark = " ✔" if f"{g.component}:{g.kind}" in plan.chosen else ""
        rows.append([g.component, g.kind + mark, str(g.modules), f"{g.mean_rel_grad:.2e}", f"{g.mass / total:.0%}", f"{g.stable_rank:.1f}"])
    print(f"{a.model} · {len(train)} calibration examples\n")
    print(_table(rows))
    for comp, ls in plan.layers.items():
        if ls:
            print(f"\n{comp}: gradient mass sits in layers {ls[0]}–{ls[-1]}; adapting only those")
    print(f"\n{plan.matched_modules} modules, {plan.trainable_params:,} LoRA params\n")
    print(plan.snippet())
    for n in plan.notes:
        print(f"  note: {n}")
    out = plan.to_json()
    if a.verify:
        cands = {"recommended": plan.lora_config, **sensitivity.baselines(stats, plan.lora_config["r"])}
        res = sensitivity.verify(model, cands, train, held_out, a.steps, a.lr)
        print(f"\nverify: {a.steps} steps each, held-out loss on {len(held_out)} example(s)")
        rows = [["config", "eval loss", "trainable"]]
        for k, v in res.items():
            rows.append([k, f"{v['eval_loss']:.4f}", f"{v['trainable']:,}"])
        print(_table(rows))
        out["verify"] = res
    _write(a.out, out)
    return 0


# --------------------------------------------------------------------------- argparse


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser("model-probe", description="Find where a VLM/LLM loses accuracy, what to adapt, and the cheapest token budget")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def data_args(p):
        p.add_argument("data", help="dataset dir with items.jsonl (+ schema.json)")
        p.add_argument("--schema", help="schema file (default: <data>/schema.json or per-item)")

    def vision_args(p):
        p.add_argument("--family", choices=sorted(FACTORS), default="qwen2.5-vl", help="sets px per visual token")
        p.add_argument("--factor", type=int, help="px per visual token side (overrides --family)")

    def backend_args(p):
        p.add_argument("--backend", default="demo", help="'demo' or an OpenAI-compatible base URL, e.g. http://localhost:8000/v1")
        p.add_argument("--model", help="served model name (endpoint backends)")
        p.add_argument("--api-key", help="or set MODEL_PROBE_API_KEY")
        p.add_argument("--concurrency", type=int, default=4)
        p.add_argument("--extra-body", help="JSON merged into every request body")

    p = sub.add_parser("demo", help="write a synthetic calibration set")
    p.add_argument("out", nargs="?", default="probe-demo")
    p.set_defaults(fn=cmd_demo)

    p = sub.add_parser("lint", help="check extraction schemas / tool definitions")
    p.add_argument("files", nargs="+")
    p.add_argument("--max-depth", type=int, default=3)
    p.add_argument("--strict", action="store_true", help="exit 1 on warnings too")
    p.set_defaults(fn=cmd_lint)

    p = sub.add_parser("budget", help="visual tokens per page, small-text loss, server resize and context checks")
    data_args(p), vision_args(p)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--tokens", type=int, default=1280, help="max visual tokens (default 1280)")
    g.add_argument("--max-pixels", type=int)
    p.add_argument("--server-max-pixels", type=int, help="the max_pixels your server's processor uses")
    p.add_argument("--max-model-len", type=int)
    p.add_argument("--prompt-tokens", type=int, default=400)
    p.add_argument("--max-output-tokens", type=int, default=1024)
    p.add_argument("--min-text-px", type=float, default=8.0)
    p.set_defaults(fn=cmd_budget)

    p = sub.add_parser("pareto", help="sweep visual-token budgets against field F1 and TTFT")
    data_args(p), vision_args(p), backend_args(p)
    p.add_argument("--tokens", help="comma-separated max visual tokens (default 256..4096)")
    p.add_argument("--tolerance", type=float, default=0.01)
    p.add_argument("--free", action="store_true", help="free-form decoding instead of schema-constrained")
    p.add_argument("--json", help="write points to this file")
    p.set_defaults(fn=cmd_pareto)

    p = sub.add_parser("diagnose", help="attribute failures to resolution / layout / context / schema / decoder")
    data_args(p), vision_args(p), backend_args(p)
    p.add_argument("--tokens", type=int, default=1024, help="the visual budget you serve at")
    p.add_argument("--hires-mult", type=int, default=4)
    p.add_argument("--max-probes", type=int, default=24, help="crop/trim probes per item")
    p.add_argument("--out", help="write the diagnosis JSON (feed it to lora-plan)")
    p.add_argument("--no-grammar", action="store_true", help="skip the structured-output latency check")
    p.set_defaults(fn=cmd_diagnose)

    p = sub.add_parser("run", help="score a checkpoint and save every field's outcome with slices")
    data_args(p), vision_args(p), backend_args(p)
    p.add_argument("--tokens", type=int, default=1024, help="visual budget")
    p.add_argument("--free", action="store_true", help="free-form decoding instead of schema-constrained")
    p.add_argument("--label", help="name for this run (default: model name)")
    p.add_argument("--out", required=True, help="run file to write")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("diff", help="compare two run files: per-slice deltas and fields that flipped")
    p.add_argument("a"), p.add_argument("b")
    p.add_argument("--top", type=int, default=8, help="flipped fields to list")
    p.add_argument("--fail-under", type=float, default=0.05, help="exit 1 if any slice drops by this much")
    p.add_argument("--min-fields", type=int, default=5, help="ignore slices smaller than this")
    p.add_argument("--json", help="write the diff to this file")
    p.set_defaults(fn=cmd_diff)

    p = sub.add_parser("sample", help="stratified probe set from a large dataset")
    data_args(p), vision_args(p)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--out", required=True, help="new dataset dir")
    p.add_argument("--run", help="run file; failing items are preferred")
    p.add_argument("--hard", type=float, default=0.5, help="share of each bucket taken from failing items")
    p.add_argument("--tokens", type=int, default=1024, help="visual budget used for the small-text slice")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--copy", action="store_true", help="copy images/schemas instead of pointing at the source")
    p.set_defaults(fn=cmd_sample)

    p = sub.add_parser("merge-check", help="adapter vs merged vs quantized: token drift and field flips (needs [torch])")
    data_args(p), vision_args(p)
    p.add_argument("--model", required=True, help="base model id or path")
    p.add_argument("--adapter", required=True, help="PEFT adapter dir or hub id")
    p.add_argument("--quantize", choices=["int8"], help="also test a dynamic-int8 copy of the merge (CPU)")
    p.add_argument("--compare", help="another checkpoint to test against the adapter (e.g. your FP8/AWQ export)")
    p.add_argument("--tokens", type=int, help="visual budget (default: native)")
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--device")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--out", help="dir for per-variant run files")
    p.set_defaults(fn=cmd_merge_check)

    p = sub.add_parser("lora-plan", help="gradient sensitivity per module -> LoraConfig (needs [torch])")
    data_args(p), vision_args(p)
    p.add_argument("--model", required=True, help="Hugging Face model id or local path")
    p.add_argument("--diagnosis", help="JSON from `diagnose --out`")
    p.add_argument("--tokens", type=int, help="resize pages to this visual budget (default: native)")
    p.add_argument("--limit", type=int, default=64, help="max calibration examples")
    p.add_argument("--coverage", type=float, default=0.8, help="share of gradient mass the chosen kinds must cover")
    p.add_argument("--device")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--verify", action="store_true", help="short-train recommended vs q/v vs all-linear and compare held-out loss")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--out", help="write the plan JSON")
    p.set_defaults(fn=cmd_lora_plan)

    a = ap.parse_args(argv)
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
