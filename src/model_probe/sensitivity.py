"""Where would LoRA help? Per-module gradient sensitivity on your own data -> a LoraConfig.

For every nn.Linear we accumulate, over the calibration batches:
  rel_grad     ||dL/dW|| / ||W||   how hard the loss pulls on this module, scale-free
  stable_rank  ||G||_F^2 / ||G||_2^2   how many directions that pull uses (low -> small r suffices)

Modules are grouped by component (vision / projector / lm, from their names), by kind (q_proj,
down_proj, qkv, ...) and by layer. The plan keeps the kinds that carry most of the gradient mass,
restricts to the layers where that mass sits, and sizes r from the stable rank. It is a ranked
starting point, not a guarantee: `verify()` trains each candidate briefly and compares eval loss.
Needs the `torch` extra.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable

COMPONENTS = [
    ("projector", re.compile(r"(^|\.)(multi_modal_projector|mm_projector|merger|connector|aligner|mlp1|visual_projection)(\.|$)")),
    ("vision", re.compile(r"(^|\.)(visual|vision_tower|vision_model|vision_encoder|image_encoder|vit|vision)(\.|$)")),
]
SKIP = re.compile(r"(^|\.)(lm_head|embed_tokens|wte|wpe|embed_out|output_layer)$")
LAYER = re.compile(r"\.(\d+)\.")


def kind_of(name: str) -> str:
    """Leaf name, or parent.leaf when the leaf is an index (nn.Sequential: 'mlp.0')."""
    parts = name.split(".")
    return ".".join(parts[-2:]) if parts[-1].isdigit() and len(parts) > 1 else parts[-1]


def component_of(name: str) -> str:
    for comp, pat in COMPONENTS:
        if pat.search(name):
            return comp
    return "lm"


@dataclass
class ModuleStat:
    name: str
    component: str
    kind: str
    layer: int | None
    params: int
    shape: tuple[int, int] = (0, 0)  # (out_features, in_features)
    rel_grad: float = 0.0
    stable_rank: float = 0.0


@dataclass
class Group:
    component: str
    kind: str
    modules: int
    params: int
    mean_rel_grad: float
    mass: float
    stable_rank: float


@dataclass
class Plan:
    lora_config: dict
    groups: list[Group]
    chosen: list[str]
    layers: dict[str, list[int] | None]
    matched_modules: int
    trainable_params: int
    notes: list[str] = field(default_factory=list)

    def snippet(self) -> str:
        c = self.lora_config
        lines = ["from peft import LoraConfig", "", "config = LoraConfig("]
        for k in ("r", "lora_alpha", "lora_dropout", "target_modules", "modules_to_save", "bias"):
            if c.get(k) is not None:
                lines.append(f"    {k}={c[k]!r},")
        lines.append(")")
        return "\n".join(lines)

    def to_json(self) -> dict:
        return {"lora_config": self.lora_config, "chosen": self.chosen, "layers": self.layers,
                "matched_modules": self.matched_modules, "trainable_params": self.trainable_params,
                "notes": self.notes, "groups": [asdict(g) for g in self.groups]}


def _spectral(g, iters: int = 6) -> float:
    import torch
    v = torch.randn(g.shape[1], 1, device=g.device, dtype=g.dtype, generator=None)
    for _ in range(iters):
        u = g @ v
        u = u / (u.norm() + 1e-12)
        v = g.T @ u
        v = v / (v.norm() + 1e-12)
    return float((g @ v).norm())


def module_stats(model, batches: Iterable[dict], loss_fn: Callable[[Any, dict], Any] | None = None) -> list[ModuleStat]:
    """Accumulate gradient statistics for every Linear weight. Only Linear weights get gradients,
    which keeps memory to one gradient copy of those weights."""
    import torch
    from torch import nn

    torch.manual_seed(0)
    linears = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear) and not SKIP.search(n)}
    if not linears:
        raise ValueError("no nn.Linear modules found")
    for p in model.parameters():
        p.requires_grad_(False)
    for m in linears.values():
        m.weight.requires_grad_(True)
    stats = {n: ModuleStat(n, component_of(n), kind_of(n),
                           int(LAYER.search(n).group(1)) if LAYER.search(n) else None, m.weight.numel(),
                           (m.out_features, m.in_features))
             for n, m in linears.items()}
    model.eval()
    n_batches = 0
    for batch in batches:
        model.zero_grad(set_to_none=True)
        loss = loss_fn(model, batch) if loss_fn else model(**batch).loss
        loss.backward()
        n_batches += 1
        with torch.no_grad():
            for n, m in linears.items():
                g = m.weight.grad
                if g is None:
                    continue
                g = g.float()
                fro = float(g.norm())
                stats[n].rel_grad += fro / (float(m.weight.float().norm()) + 1e-12)
                spec = _spectral(g)
                stats[n].stable_rank += (fro * fro) / (spec * spec + 1e-12) if fro > 0 else 0.0
    model.zero_grad(set_to_none=True)
    if not n_batches:
        raise ValueError("no calibration batches")
    for s in stats.values():
        s.rel_grad /= n_batches
        s.stable_rank /= n_batches
    return list(stats.values())


def group(stats: list[ModuleStat]) -> list[Group]:
    acc: dict[tuple[str, str], list[ModuleStat]] = defaultdict(list)
    for s in stats:
        acc[(s.component, s.kind)].append(s)
    out = []
    for (comp, kind), ms in acc.items():
        out.append(Group(comp, kind, len(ms), sum(m.params for m in ms),
                         sum(m.rel_grad for m in ms) / len(ms), sum(m.rel_grad for m in ms),
                         _median([m.stable_rank for m in ms])))
    return sorted(out, key=lambda g: -g.mass)


def _median(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else 0.0


def _alt(xs: Iterable[str]) -> str:
    return "|".join(re.escape(x) for x in sorted(set(xs)))


def plan(stats: list[ModuleStat], diagnosis: dict | None = None, coverage: float = 0.8,
         layer_focus: float = 0.75, max_rank: int = 64) -> Plan:
    groups = group(stats)
    notes: list[str] = []
    shares = (diagnosis or {}).get("shares", {})
    comp_mean = {c: _mean([s.rel_grad for s in stats if s.component == c]) for c in ("lm", "vision", "projector")}

    use = {"lm"}
    if comp_mean["vision"] and comp_mean["vision"] >= 0.5 * comp_mean["lm"]:
        use.add("vision")
    if shares.get("layout", 0) >= 0.25 and comp_mean["vision"]:
        use.add("vision")
        notes.append("vision attention adapted: diagnose attributes >=25% of failures to layout")
    save_projector = bool(comp_mean["projector"]) and (shares.get("layout", 0) >= 0.15 or comp_mean["projector"] >= comp_mean["lm"])
    if shares.get("resolution", 0) >= 0.5:
        notes.append(f"{shares['resolution']:.0%} of failures are resolution: raise max_pixels first; LoRA cannot recover unseen pixels")
    if shares.get("schema_order", 0) >= 0.3:
        notes.append(f"{shares['schema_order']:.0%} of failures come from schema order: fix the schema (model-probe lint) before training")
    if shares.get("context", 0) >= 0.3:
        notes.append(f"{shares['context']:.0%} of failures are buried context: trim/retrieve before training")

    chosen: dict[str, list[str]] = {}
    layers: dict[str, list[int] | None] = {}
    for comp in sorted(use):
        gs = [g for g in groups if g.component == comp]
        total = sum(g.mass for g in gs)
        pick, run = [], 0.0
        for g in gs:
            if len(pick) >= 2 and run >= coverage * total:
                break
            pick.append(g.kind)
            run += g.mass
        chosen[comp] = pick
        layers[comp] = _focus_layers([s for s in stats if s.component == comp and s.kind in pick], layer_focus)

    picked = [s for s in stats if s.component in chosen and s.kind in chosen[s.component]
              and (layers[s.component] is None or s.layer in layers[s.component])]
    sr = _median([s.stable_rank for s in picked]) or 4.0
    r = int(min(max_rank, max(8, 2 ** math.ceil(math.log2(max(1.0, 2 * sr))))))
    roots = {c: sorted({pat.search(x.name).group(2) for x in stats if x.component == c})
             for c, pat in COMPONENTS}
    target = _regex(chosen, layers, roots)
    rx = re.compile(target)
    matched = [s for s in stats if rx.fullmatch(s.name)]
    if {s.name for s in matched} != {s.name for s in picked}:
        notes.append("target regex does not match the chosen set exactly; check module names")
    trainable = sum(_lora_params(s, r) for s in matched)
    projector_names = sorted({_projector_root(s.name) for s in stats if s.component == "projector"}) if save_projector else []
    if projector_names:
        notes.append("projector trained fully via modules_to_save")
    cfg = {"r": r, "lora_alpha": 2 * r, "lora_dropout": 0.05, "target_modules": target,
           "modules_to_save": projector_names or None, "bias": "none"}
    return Plan(cfg, groups, [f"{c}:{k}" for c, ks in chosen.items() for k in ks], layers, len(matched), trainable, notes)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _focus_layers(ms: list[ModuleStat], share: float) -> list[int] | None:
    """Contiguous upper or lower block of layers holding `share` of the mass, if it is at most
    half the layers; otherwise None (use all layers)."""
    by_layer: dict[int, float] = defaultdict(float)
    for m in ms:
        if m.layer is not None:
            by_layer[m.layer] += m.rel_grad
    if len(by_layer) < 4:
        return None
    ls = sorted(by_layer)
    total = sum(by_layer.values())
    half = len(ls) // 2
    for block in (ls[half:], ls[:half]):
        if sum(by_layer[l] for l in block) >= share * total:
            return block
    return None


def _regex(chosen: dict[str, list[str]], layers: dict[str, list[int] | None], roots: dict[str, list[str]]) -> str:
    """peft full-matches a string target_modules against module names. Vision/projector are told
    apart by the root names this model actually uses (e.g. 'visual', 'merger')."""
    def under(comp: str) -> str:
        return f".*(^|\\.)({_alt(roots[comp])})\\." if roots.get(comp) else None

    vis, proj = under("vision"), under("projector")
    parts = []
    for comp, kinds in chosen.items():
        layer = f"(?=.*\\.({'|'.join(map(str, layers[comp]))})\\.)" if layers.get(comp) else ""
        neg = "".join(f"(?!{x})" for x in ((vis, proj) if comp == "lm" else (proj,)) if x)
        pos = f"(?={vis})" if comp == "vision" and vis else ""
        parts.append(f"{pos}{neg}{layer}.*\\.({_alt(kinds)})")
    return parts[0] if len(parts) == 1 else "|".join(f"(?:{p})" for p in parts)


def _projector_root(name: str) -> str:
    m = COMPONENTS[0][1].search(name)
    return m.group(2) if m else name


def _lora_params(s: ModuleStat, r: int) -> int:
    out_f, in_f = s.shape
    return r * (in_f + out_f)  # A is r x in, B is out x r


# --------------------------------------------------------------------------- verification


def verify(model, configs: dict[str, dict], train: list[dict], held_out: list[dict], steps: int = 30,
           lr: float = 2e-4, loss_fn: Callable[[Any, dict], Any] | None = None) -> dict[str, dict]:
    """Train each LoraConfig for `steps` on `train`, report held-out loss. The base model is
    restored (adapters unloaded) between candidates."""
    import torch
    from peft import LoraConfig, get_peft_model

    def evaluate(m) -> float:
        m.eval()
        with torch.no_grad():
            return _mean([float(loss_fn(m, b) if loss_fn else m(**b).loss) for b in held_out])

    for p in model.parameters():
        p.requires_grad_(False)
    out = {"base": {"eval_loss": evaluate(model), "trainable": 0}}
    for label, cfg in configs.items():
        torch.manual_seed(0)
        pm = get_peft_model(model, LoraConfig(**{k: v for k, v in cfg.items() if v is not None}))
        params = [p for p in pm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr)
        pm.train()
        for i in range(steps):
            b = train[i % len(train)]
            loss = loss_fn(pm, b) if loss_fn else pm(**b).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        out[label] = {"eval_loss": evaluate(pm), "trainable": sum(p.numel() for p in params)}
        model = pm.unload()
    return out


def baselines(stats: list[ModuleStat], r: int) -> dict[str, dict]:
    """The two presets people default to, for `verify` to compare against (exact module names)."""
    lm = [s for s in stats if s.component == "lm"]
    qv_kinds = [k for k in ("q_proj", "v_proj") if any(s.kind == k for s in lm)] or sorted({s.kind for s in lm})[:2]
    base = {"r": r, "lora_alpha": 2 * r, "lora_dropout": 0.05}
    return {
        "q_proj+v_proj": {**base, "target_modules": [s.name for s in lm if s.kind in qv_kinds]},
        "all-linear": {**base, "target_modules": [s.name for s in stats if s.component != "projector"]},
    }


def non_linear_matches(model, target: str) -> list[str]:
    """Modules the target regex would hit that are not nn.Linear (peft would refuse or misbehave)."""
    from torch import nn
    rx = re.compile(target)
    return [n for n, m in model.named_modules() if n and rx.fullmatch(n) and not isinstance(m, nn.Linear)]
