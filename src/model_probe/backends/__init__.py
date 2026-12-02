"""Model backends: `demo` or any OpenAI-compatible base URL."""

from __future__ import annotations

from .base import Backend, Reply, Request, render_prompt
from .demo import DemoBackend
from .openai_compat import OpenAICompatBackend

__all__ = ["Backend", "DemoBackend", "OpenAICompatBackend", "Reply", "Request", "make_backend", "render_prompt"]


def make_backend(spec: str, model: str | None = None, api_key: str | None = None,
                 concurrency: int = 4, extra_body: dict | None = None) -> Backend:
    if spec == "demo":
        return DemoBackend()
    if spec.startswith(("http://", "https://")):
        if not model:
            raise SystemExit("--model is required with an endpoint URL")
        return OpenAICompatBackend(spec, model, api_key, concurrency=concurrency, extra_body=extra_body)
    raise SystemExit(f"backend must be 'demo' or an OpenAI-compatible base URL, got {spec!r}")
