"""Any OpenAI-compatible server (vLLM, SGLang, TGI, llama.cpp, LM Studio); TTFT is measured from the stream."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from typing import Any

import httpx

from .base import Reply, Request, render_prompt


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
