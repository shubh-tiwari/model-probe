"""Model backends. `openai` talks to any OpenAI-compatible server (vLLM, SGLang, TGI, llama.cpp,
LM Studio) and measures TTFT from the stream. `demo` is a toy reader for the bundled synthetic
set so every command can be tried without a GPU; its numbers say nothing about a real model."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from PIL import Image

from .data import Item, flatten


@dataclass
class Request:
    item: Item
    prompt: str
    schema: dict | None
    constrained: bool = True
    image: Image.Image | None = None   # already resized / cropped
    text: str | None = None            # possibly trimmed context
    meta: dict = field(default_factory=dict)


@dataclass
class Reply:
    text: str
    ttft_ms: float
    total_ms: float
    prompt_tokens: int | None = None
    visual_tokens: int | None = None


class Backend(Protocol):
    name: str

    async def extract(self, req: Request) -> Reply: ...


def render_prompt(req: Request) -> str:
    parts = [req.prompt]
    if req.schema is not None:
        parts.append("JSON schema:\n" + json.dumps(req.schema, ensure_ascii=False))
    if req.text is not None:
        parts.append("Document:\n" + req.text)
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- OpenAI-compatible


class OpenAICompatBackend:
    name = "openai"

    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 120,
                 max_tokens: int = 2048, concurrency: int = 4, extra_body: dict | None = None,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.max_tokens, self.extra_body = model, max_tokens, extra_body or {}
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.AsyncClient(timeout=timeout, transport=transport)
        self.sem = asyncio.Semaphore(concurrency)

    def body(self, req: Request) -> dict:
        content: list[dict[str, Any]] = []
        if req.image is not None:
            buf = io.BytesIO()
            req.image.convert("RGB").save(buf, format="PNG")
            content.append({"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}})
        content.append({"type": "text", "text": render_prompt(req)})
        body: dict[str, Any] = {
            "model": self.model, "messages": [{"role": "user", "content": content}],
            "temperature": 0, "seed": 0, "max_tokens": self.max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, **self.extra_body,
        }
        if req.constrained and req.schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "extraction", "schema": req.schema}}
        return body

    async def extract(self, req: Request) -> Reply:
        async with self.sem:
            t0 = time.perf_counter()
            ttft, chunks, usage = None, [], {}
            async with self.client.stream("POST", self.url, json=self.body(req), headers=self.headers) as r:
                if r.status_code >= 400:
                    raise RuntimeError(f"{r.status_code} from {self.url}: {(await r.aread())[:300]!r}")
                async for line in r.aiter_lines():
                    if not line.startswith("data:") or line.strip() == "data: [DONE]":
                        continue
                    ev = json.loads(line[5:])
                    usage = ev.get("usage") or usage
                    for ch in ev.get("choices", []):
                        delta = (ch.get("delta") or {}).get("content")
                        if delta:
                            ttft = ttft or (time.perf_counter() - t0) * 1000
                            chunks.append(delta)
            total = (time.perf_counter() - t0) * 1000
            return Reply("".join(chunks), ttft or total, total, usage.get("prompt_tokens"))

    async def aclose(self) -> None:
        await self.client.aclose()


# --------------------------------------------------------------------------- demo


def _u(*parts: Any) -> float:
    """Deterministic uniform [0, 1) from the inputs."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) / 2**32


def _corrupt(v: Any, key: str) -> Any:
    """A plausible misread: swap/alter digits or letters, the way washed-out text gets misread."""
    s = str(v)
    swaps = {"0": "8", "8": "3", "1": "7", "5": "6", "6": "5", "3": "8", "7": "1", "O": "D", "I": "1", "S": "5"}
    for i in sorted(range(len(s)), key=lambda i: _u(key, i)):
        if s[i] in swaps:
            out = s[:i] + swaps[s[i]] + s[i + 1:]
            return type(v)(out) if isinstance(v, (int, float)) else out
    return s[::-1] if len(s) > 1 else s + "?"


def _unflatten(flat: dict[str, Any]) -> dict:
    root: dict = {}
    for path, v in flat.items():
        keys = path.split(".")
        cur: Any = root
        for k, nxt in zip(keys, keys[1:] + [None]):
            container = [] if nxt is not None and nxt.isdigit() else {}
            if isinstance(cur, list):
                i = int(k)
                while len(cur) <= i:
                    cur.append(None)
                if nxt is None:
                    cur[i] = v
                else:
                    cur[i] = cur[i] if cur[i] is not None else container
                    cur = cur[i]
            else:
                if nxt is None:
                    cur[k] = v
                else:
                    cur = cur.setdefault(k, container)
    return root


class DemoBackend:
    """Reads a field correctly when its text is still tall enough after resizing, with a per-field
    threshold, a clutter penalty on dense pages and a 'lost in the middle' penalty for long text.
    Under schema-constrained decoding it follows the schema's key order, so a total placed before
    the line items gets written early (from a partial sum). Free decoding sometimes adds prose."""

    name = "demo"

    def __init__(self, ms_per_visual_token: float = 0.35, ms_per_text_token: float = 0.05):
        self.ms_v, self.ms_t = ms_per_visual_token, ms_per_text_token

    async def extract(self, req: Request) -> Reply:
        from .schema_lint import ordering_traps

        it, gold = req.item, flatten(req.item.gold)
        out: dict[str, Any] = {}
        dense = it.meta.get("rows", 0) >= 15
        crop_field = req.meta.get("crop_field")
        if req.image is not None:
            scale = req.meta.get("scale", 1.0)
            for k, v in gold.items():
                if crop_field and k != crop_field:
                    continue
                h = it.meta.get("text_px", {}).get(k) or self._box_h(it, k)
                need = 4.5 + 3.0 * _u(it.id, k) + (2.0 if dense and not crop_field else 0.0)
                out[k] = v if h * scale >= need else _corrupt(v, it.id + k)
        else:
            text = req.text or ""
            long = len(text) // 4 > 1500
            for k, v in gold.items():
                ev = it.evidence.get(k.split(".")[0]) or it.evidence.get(k)
                if ev and ev not in text:
                    continue
                pos = text.find(ev) / max(1, len(text)) if ev else 0.0
                if long and 0.3 < pos < 0.7 and _u(it.id, k, "mid") < 0.7:
                    continue  # buried in the middle: the model never surfaces it
                if k in it.meta.get("computed", []):
                    out[k] = _corrupt(v, it.id + k)  # needs arithmetic over the text: a reasoning slip
                else:
                    out[k] = v
        pred = _unflatten(out)
        if req.constrained and req.schema is not None:
            for trap in ordering_traps(req.schema):
                arr = pred.get(trap.array_field)
                if trap.object_path == "" and isinstance(arr, list) and arr and _u(it.id, "trap") < 0.6:
                    half = arr[: max(1, len(arr) // 2)]
                    amt = [x.get("amount") for x in half if isinstance(x, dict) and isinstance(x.get("amount"), (int, float))]
                    if amt and trap.aggregate_field in pred:
                        pred[trap.aggregate_field] = round(sum(amt), 2)
            text_out = json.dumps(pred)
        else:
            text_out = json.dumps(pred, indent=1)
            if _u(it.id, "fmt") < 0.25:
                text_out = "Here are the extracted fields:\n" + text_out.replace("\n}", ",\n}") + "\nLet me know if you need anything else."
        vt = req.meta.get("visual_tokens", 0)
        tt = len(render_prompt(req)) // 4
        ttft = 60 + vt * self.ms_v + tt * self.ms_t
        return Reply(text_out, ttft, ttft + len(text_out) // 4 * 12, tt + vt, vt or None)

    @staticmethod
    def _box_h(it: Item, k: str) -> float:
        b = it.bboxes.get(k)
        return (b[3] - b[1]) * 0.7 if b else 12.0


def make_backend(spec: str, model: str | None = None, api_key: str | None = None,
                 concurrency: int = 4, extra_body: dict | None = None) -> Backend:
    if spec == "demo":
        return DemoBackend()
    if spec.startswith(("http://", "https://")):
        if not model:
            raise SystemExit("--model is required with an endpoint URL")
        return OpenAICompatBackend(spec, model, api_key, concurrency=concurrency, extra_body=extra_body)
    raise SystemExit(f"backend must be 'demo' or an OpenAI-compatible base URL, got {spec!r}")
