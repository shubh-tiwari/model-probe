"""Localize failures: for every field the model gets wrong at your serving budget, re-ask under
targeted perturbations and see which one fixes it.

  free decoding fixes it      -> schema_order  (key order / constraints hurt; see `model-probe lint`)
  4x visual budget fixes it   -> resolution    (text washed out by visual token compression)
  cropping to the field fixes -> layout        (page-level clutter / cross-modal alignment: projector)
  trimming context fixes it   -> context       (LLM: evidence buried in a long prompt)
  nothing fixes it            -> decoder       (reasoning slip, hallucination, omission)
  over the per-item probe cap -> unprobed      (not attributed; raise --max-probes)

Format is measured separately: how often free decoding returns something that is not one clean
JSON object, and how often any reply cannot be parsed at all.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field

from ..backends import Backend
from ..core.dataset import Dataset
from ..core.scoring import FieldScore
from ..core.runner import Result, build, run
from ..core.vision import Budget

STAGES = ["schema_order", "resolution", "layout", "context", "decoder", "unprobed"]

ADVICE = {
    "schema_order": "Fix the schema before training: run `model-probe lint` and move aggregates/answers after the fields they depend on.",
    "resolution": "Raise max_pixels (run `model-probe pareto` for the cheapest budget that holds F1). LoRA on the vision tower will not recover pixels that were never seen.",
    "layout": "Train the projector/merger (modules_to_save) and the vision attention blocks, or tile dense regions before extraction.",
    "context": "Retrieve or trim before extraction, or put the evidence near the start; LoRA rarely fixes lost-in-the-middle.",
    "decoder": "Adapt the language model (attention + MLP projections); this is where LoRA pays off.",
}


@dataclass
class Diagnosis:
    budget_tokens: int | None
    fields_total: int
    base: dict
    stages: dict[str, int]
    examples: dict[str, list[str]]
    format: dict[str, float]
    advice: list[str] = field(default_factory=list)

    @property
    def failures(self) -> int:
        return sum(v for k, v in self.stages.items() if k != "unprobed")

    def share(self, stage: str) -> float:
        return self.stages.get(stage, 0) / self.failures if self.failures else 0.0

    def to_json(self) -> dict:
        d = asdict(self)
        d["shares"] = {s: round(self.share(s), 3) for s in STAGES}
        return d


def _fixed(results: list[Result], key: str) -> bool:
    return any(key in r.score.correct for r in results)


async def diagnose(ds: Dataset, backend: Backend, budget_tokens: int = 1024, factor: int = 28,
                   hires_mult: int = 4, max_probes_per_item: int = 24) -> Diagnosis:
    b = Budget.from_tokens(budget_tokens, factor)
    hb = Budget.from_tokens(budget_tokens * hires_mult, factor)
    reqs = []
    for it in ds.items:
        reqs.append(("base", build(ds, it, b if it.image else None, constrained=True)))
        reqs.append(("free", build(ds, it, b if it.image else None, constrained=False)))
        if it.image:
            reqs.append(("hires", build(ds, it, hb, constrained=True)))
    first = await run(backend, reqs)
    by_item: dict[str, dict[str, Result]] = defaultdict(dict)
    for r in first:
        by_item[r.item.id][r.variant] = r

    # second round: crop (image) or trim (text) per failing field that has a box / evidence
    probes = []
    for it in ds.items:
        base = by_item[it.id]["base"]
        failing = [k.split(":", 1)[1] for k in base.score.wrong + base.score.missing
                   if k not in by_item[it.id]["free"].score.correct
                   and ("hires" not in by_item[it.id] or k not in by_item[it.id]["hires"].score.correct)]
        n = 0
        for k in failing:
            if n >= max_probes_per_item:
                break
            if it.image and k in it.bboxes:
                probes.append((f"crop:{k}", build(ds, it, b, constrained=True, crop_field=k)))
                n += 1
            elif it.text and (it.evidence.get(k.split(".")[0]) or it.evidence.get(k)):
                probes.append((f"trim:{k}", build(ds, it, None, constrained=True, trim_field=k)))
                n += 1
    second = await run(backend, probes) if probes else []
    for r in second:
        by_item[r.item.id][r.variant] = r

    stages: Counter = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    base_total = FieldScore()
    for it in ds.items:
        rs = by_item[it.id]
        base = rs["base"]
        base_total += base.score
        for key in base.score.wrong + base.score.missing:
            k = key.split(":", 1)[1]
            if _fixed([rs["free"]], key):
                stage = "schema_order"
            elif "hires" in rs and _fixed([rs["hires"]], key):
                stage = "resolution"
            elif f"crop:{k}" in rs and _fixed([rs[f"crop:{k}"]], key):
                stage = "layout"
            elif f"trim:{k}" in rs and _fixed([rs[f"trim:{k}"]], key):
                stage = "context"
            elif (it.image and k in it.bboxes and f"crop:{k}" not in rs) or (
                    it.text and (it.evidence.get(k.split(".")[0]) or it.evidence.get(k)) and f"trim:{k}" not in rs):
                stage = "unprobed"
            else:
                stage = "decoder"
            stages[stage] += 1
            if len(examples[stage]) < 5:
                examples[stage].append(key)

    frees = [rs["free"] for rs in by_item.values()]
    bases = [rs["base"] for rs in by_item.values()]
    fmt = {
        "free_not_clean_json": round(sum(not r.strict for r in frees) / len(frees), 3),
        "free_unparseable": round(sum(r.pred is None for r in frees) / len(frees), 3),
        "constrained_unparseable": round(sum(r.pred is None for r in bases) / len(bases), 3),
    }
    d = Diagnosis(budget_tokens if any(it.image for it in ds.items) else None,
                  len(base_total.correct) + len(base_total.wrong) + len(base_total.missing),
                  {"f1": round(base_total.f1, 3), "precision": round(base_total.precision, 3), "recall": round(base_total.recall, 3)},
                  {s: stages.get(s, 0) for s in STAGES}, dict(examples), fmt)
    ranked = sorted((s for s in STAGES if s != "unprobed" and stages.get(s) and d.share(s) >= 0.05), key=lambda s: -stages[s])
    d.advice = [f"{s} ({d.share(s):.0%} of failures): {ADVICE[s]}" for s in ranked]
    if fmt["free_not_clean_json"] > 0.05:
        d.advice.append(f"format: {fmt['free_not_clean_json']:.0%} of free-form replies are not clean JSON; serve with "
                        "response_format / guided decoding, or include strict-JSON targets in the fine-tune.")
    return d
