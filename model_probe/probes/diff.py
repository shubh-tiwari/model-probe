"""`diff`: compare two run files field by field. Overall accuracy can stay flat while a merge or a
quantization breaks small numbers or nested tables; the per-slice deltas and the list of fields
that flipped show where."""

from __future__ import annotations

from dataclasses import dataclass, field

from .run import slice_table, summary


@dataclass
class Flip:
    item: str
    field: str
    gold: object
    before: object
    after: object
    slices: list[str]


@dataclass
class SliceDelta:
    slice: str
    n: int
    before: float
    after: float
    broke: int
    fixed: int

    @property
    def delta(self) -> float:
        return self.after - self.before


@dataclass
class Diff:
    a: str
    b: str
    summary_a: dict
    summary_b: dict
    slices: list[SliceDelta]
    broke: list[Flip] = field(default_factory=list)
    fixed: list[Flip] = field(default_factory=list)
    unmatched: int = 0

    def regressions(self, threshold: float, min_fields: int = 5) -> list[SliceDelta]:
        return [s for s in self.slices if s.n >= min_fields and s.delta <= -threshold]

    def to_json(self) -> dict:
        return {"a": self.a, "b": self.b, "summary_a": self.summary_a, "summary_b": self.summary_b,
                "slices": [{**s.__dict__, "delta": round(s.delta, 4)} for s in self.slices],
                "broke": [f.__dict__ for f in self.broke], "fixed": [f.__dict__ for f in self.fixed],
                "unmatched_items": self.unmatched}


def diff(a: dict, b: dict) -> Diff:
    """Compare on the items and fields both runs share."""
    bi = {it["id"]: it for it in b["items"]}
    shared = [it for it in a["items"] if it["id"] in bi]
    unmatched = len(a["items"]) - len(shared) + len(b["items"]) - len(shared)
    ra = {**a, "items": shared}
    rb = {**b, "items": [bi[it["id"]] for it in shared]}
    broke, fixed = [], []
    per_slice: dict[str, list[int]] = {}
    for it in shared:
        other = bi[it["id"]]
        for k, fa in it["fields"].items():
            fb = other["fields"].get(k)
            if fb is None:
                continue
            slices = ["all"] + it["slices"] + fa["slices"]
            was, now = fa["status"] == "correct", fb["status"] == "correct"
            if was != now:
                flip = Flip(it["id"], k, fa["gold"], fa["pred"], fb["pred"], it["slices"] + fa["slices"])
                (fixed if now else broke).append(flip)
                for s in slices:
                    c = per_slice.setdefault(s, [0, 0])
                    c[0 if was else 1] += 1
    ta, tb = slice_table(ra), slice_table(rb)
    rows = [SliceDelta(s, ta[s]["n"], ta[s]["accuracy"], tb.get(s, {"accuracy": 0.0})["accuracy"],
                       per_slice.get(s, [0, 0])[0], per_slice.get(s, [0, 0])[1]) for s in ta]
    rows.sort(key=lambda r: (r.slice != "all", r.delta, r.slice))
    return Diff(a.get("label", "a"), b.get("label", "b"), summary(ra), summary(rb), rows, broke, fixed, unmatched)
