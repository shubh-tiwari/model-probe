"""Static checks for extraction schemas and tool definitions.

Accepts a JSON Schema, an OpenAI-style tool ({"function": {"parameters": ...}}), an Anthropic-style
tool ({"input_schema": ...}) or a list of tools. Pure Python, no model needed.

Key order matters because constrained decoders emit keys in schema order: a `total` placed before
`line_items` must be written before the model has read the items, and a `reasoning` field placed
after the answer can no longer influence it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterator

AGGREGATE = re.compile(r"(^|_)(total|subtotal|grand_?total|sum|count|amount_due|balance_due|net_amount|tax_total|num_\w+|n_\w+)($|_)", re.I)
REASONING = re.compile(r"^(reasoning|rationale|explanation|thoughts?|analysis|notes_on_\w+|chain_of_thought|justification)$", re.I)
VAGUE = {"data", "value", "info", "details", "misc", "other", "field", "item", "content", "result", "stuff", "text", "val", "obj"}
DATE_HINT = re.compile(r"(^|_)(date|dob|issued|expiry|expires|valid_(from|until|to)|birth|due)($|_)", re.I)
AMOUNT_HINT = re.compile(r"(^|_)(amount|price|total|subtotal|tax|fee|cost|balance)($|_)", re.I)


@dataclass
class Issue:
    code: str
    severity: str  # error | warn | info
    path: str
    message: str
    fix: str = ""

    def __str__(self) -> str:
        loc = self.path or "<root>"
        return f"{self.severity.upper():5} {self.code:16} {loc}: {self.message}" + (f"\n      fix: {self.fix}" if self.fix else "")


@dataclass
class Trap:
    object_path: str
    aggregate_field: str
    array_field: str


def unwrap(doc: Any) -> list[tuple[str, dict]]:
    """Return [(name, schema)] from a schema, a tool, or a list of tools."""
    if isinstance(doc, list):
        return [x for d in doc for x in unwrap(d)]
    if isinstance(doc, dict):
        if "function" in doc and isinstance(doc["function"], dict):
            f = doc["function"]
            return [(f.get("name", "tool"), f.get("parameters", {}))]
        if "input_schema" in doc:
            return [(doc.get("name", "tool"), doc["input_schema"])]
        if "parameters" in doc and "name" in doc:
            return [(doc["name"], doc["parameters"])]
        if "json_schema" in doc and isinstance(doc["json_schema"], dict):
            return [(doc["json_schema"].get("name", "schema"), doc["json_schema"].get("schema", {}))]
        return [("schema", doc)]
    raise ValueError("expected a JSON object or a list of tools")


def _resolve(node: dict, root: dict) -> dict:
    ref = node.get("$ref") if isinstance(node, dict) else None
    if isinstance(ref, str) and ref.startswith("#/"):
        cur: Any = root
        for part in ref[2:].split("/"):
            cur = cur.get(part, {}) if isinstance(cur, dict) else {}
        return cur if isinstance(cur, dict) else {}
    return node


def _types(node: dict) -> set[str]:
    t = node.get("type")
    if isinstance(t, list):
        return set(t)
    if isinstance(t, str):
        return {t}
    for k in ("anyOf", "oneOf"):
        if k in node:
            return {x for sub in node[k] if isinstance(sub, dict) for x in _types(sub)}
    return set()


def walk(schema: dict, root: dict | None = None, path: str = "", depth: int = 0, seen: frozenset = frozenset()
         ) -> Iterator[tuple[str, dict, int]]:
    """Yield (path, node, object depth) for every object-or-leaf node, following local $refs."""
    root = root or schema
    ref = schema.get("$ref") if isinstance(schema, dict) else None
    if ref in seen:
        return
    node = _resolve(schema, root)
    seen = seen | {ref} if ref else seen
    yield path, node, depth
    for k in ("anyOf", "oneOf", "allOf"):
        for sub in node.get(k, []) or []:
            if isinstance(sub, dict) and _resolve(sub, root).get("type") != "null":
                yield from (x for x in walk(sub, root, path, depth, seen) if x[0] != path)
    for name, sub in (node.get("properties") or {}).items():
        if isinstance(sub, dict):
            yield from walk(sub, root, f"{path}.{name}" if path else name, depth + 1, seen)
    items = node.get("items")
    if isinstance(items, dict):
        yield from walk(items, root, f"{path}[]", depth, seen)


def ordering_traps(schema: dict) -> list[Trap]:
    traps = []
    for path, node, _ in walk(schema):
        props = list((node.get("properties") or {}).items())
        arrays = [i for i, (_, s) in enumerate(props) if "array" in _types(_resolve(s, schema))]
        for i, (name, sub) in enumerate(props):
            if AGGREGATE.search(name) and _types(_resolve(sub, schema)) & {"number", "integer", "string"}:
                later = [props[j][0] for j in arrays if j > i]
                if later:
                    traps.append(Trap(path, name, later[0]))
    return traps


def lint(doc: Any, max_depth: int = 3) -> list[Issue]:
    issues: list[Issue] = []
    for tool_name, schema in unwrap(doc):
        prefix = f"{tool_name}:" if isinstance(doc, list) or tool_name not in ("schema",) else ""
        issues += [Issue(i.code, i.severity, prefix + i.path, i.message, i.fix) for i in _lint_one(schema, max_depth)]
    order = {"error": 0, "warn": 1, "info": 2}
    return sorted(issues, key=lambda i: (order[i.severity], i.path))


def _lint_one(schema: dict, max_depth: int) -> list[Issue]:
    out: list[Issue] = []
    if not isinstance(schema, dict) or not schema:
        return [Issue("EMPTY", "error", "", "schema is empty")]
    if schema.get("type") not in ("object", None) and "properties" not in schema:
        out.append(Issue("ROOT_TYPE", "warn", "", f"root type is {schema.get('type')!r}",
                         "wrap it in an object: most structured-output servers require an object root"))

    for t in ordering_traps(schema):
        where = f"{t.object_path}.{t.aggregate_field}" if t.object_path else t.aggregate_field
        out.append(Issue("ORDER_TOTAL", "error", where,
                         f"'{t.aggregate_field}' comes before '{t.array_field}': under constrained decoding the "
                         "model commits to it before reading the items it summarises",
                         f"move '{t.aggregate_field}' after '{t.array_field}'"))

    for path, node, depth in walk(schema):
        props = node.get("properties") or {}
        names = list(props)
        leaf = path.rsplit(".", 1)[-1].rstrip("[]") if path else ""
        types = _types(node)

        if props and depth >= max_depth:
            out.append(Issue("DEEP_NESTING", "warn", path, f"object nested {depth} levels deep",
                             "flatten (e.g. 'address.city' -> 'address_city'); every level costs brace and key tokens and invites misplaced fields"))

        # answer-before-reasoning
        for i, n in enumerate(names):
            if REASONING.match(n) and any(not REASONING.match(m) for m in names[:i]):
                out.append(Issue("ORDER_REASONING", "warn", f"{path}.{n}" if path else n,
                                 f"'{n}' comes after the answer fields, so it cannot inform them",
                                 f"move '{n}' first, or drop it if you only read the answer"))
                break

        required = node.get("required")
        if props:
            req = set(required or [])
            for missing in sorted(req - set(props)):
                out.append(Issue("REQUIRED_UNKNOWN", "error", f"{path}.{missing}" if path else missing,
                                 "listed in 'required' but not defined in 'properties'"))
            if required is None and len(props) > 1:
                out.append(Issue("NO_REQUIRED", "info", path, "no 'required' list: every field is optional",
                                 "mark fields required and allow null ([\"string\", \"null\"]) so absent values are explicit"))
            if node.get("additionalProperties") is not False:
                out.append(Issue("OPEN_OBJECT", "info", path, "additionalProperties is not false",
                                 "set additionalProperties: false so the decoder can't invent keys (strict modes require it)"))

        if leaf:
            desc = node.get("description", "")
            if leaf.lower() in VAGUE or re.fullmatch(r"[a-z]{1,2}\d*|field_?\d+|col_?\d+", leaf, re.I):
                if not desc:
                    out.append(Issue("VAGUE_NAME", "warn", path, f"'{leaf}' says nothing about what to extract",
                                     "rename it after the printed label, or add a description"))
            if "string" in types and not node.get("enum"):
                if DATE_HINT.search(leaf) and not (node.get("format") or node.get("pattern") or desc):
                    out.append(Issue("DATE_FORMAT", "warn", path, "date field with no format",
                                     "add \"format\": \"date\" or a description like 'YYYY-MM-DD'"))
                if AMOUNT_HINT.search(leaf) and not (node.get("pattern") or desc):
                    out.append(Issue("AMOUNT_AS_STRING", "warn", path, "amount typed as a free string",
                                     "use type number (currency in its own field), or describe the format"))

        enum = node.get("enum")
        if isinstance(enum, list) and enum:
            out += _lint_enum(path, enum, node)
    return out


def _lint_enum(path: str, enum: list, node: dict) -> list[Issue]:
    out = []
    strs = [e for e in enum if isinstance(e, str)]
    low: dict[str, str] = {}
    for e in strs:
        k = re.sub(r"[\s_\-]+", "", e.lower())
        if k in low:
            out.append(Issue("ENUM_DUPLICATE", "error", path, f"'{low[k]}' and '{e}' differ only in case or separators"))
        low.setdefault(k, e)
    cryptic = [e for e in strs if len(e) <= 2 and not e.isdigit()]
    if cryptic and not node.get("description"):
        out.append(Issue("ENUM_CRYPTIC", "warn", path, f"short codes {cryptic[:4]} with no description",
                         "use words the document prints, or describe each code"))
    for a in strs:
        for b in strs:
            if a != b and len(a) >= 3 and a.lower() in b.lower().split("_") + b.lower().split():
                out.append(Issue("ENUM_OVERLAP", "warn", path, f"'{a}' is contained in '{b}'; the model can't tell when to pick which",
                                 "make the values mutually exclusive or describe the boundary"))
    catch_all = [e for e in strs if e.lower() in ("other", "others", "unknown", "misc", "n/a", "na", "none")]
    if len(catch_all) > 1:
        out.append(Issue("ENUM_CATCHALL", "warn", path, f"several catch-all values {catch_all}", "keep one"))
    return out


def token_estimate(schema: dict) -> dict[str, int]:
    """Rough output-token cost of filling the schema once: key names + punctuation, arrays x3."""
    keys = 0
    for path, node, _ in walk(schema):
        leaf = path.rsplit(".", 1)[-1] if path else ""
        mult = 3 if "[]" in path else 1
        if leaf and not leaf.endswith("[]"):
            keys += (len(leaf) // 4 + 3) * mult
    return {"key_tokens_per_fill": keys}
