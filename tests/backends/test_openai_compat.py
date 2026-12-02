import asyncio
import json

import httpx
from PIL import Image

from model_probe.backends import OpenAICompatBackend, Request
from model_probe.core.dataset import Item


def test_openai_backend_streams_and_constrains():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.clear()
        seen.update(json.loads(request.content))
        chunks = [{"choices": [{"delta": {"content": '{"a": '}}]}, {"choices": [{"delta": {"content": '"x"}'}}]},
                  {"choices": [], "usage": {"prompt_tokens": 321}}]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    be = OpenAICompatBackend("http://x/v1", "m", transport=httpx.MockTransport(handler))
    req = Request(item=Item("1", {"a": "x"}), prompt="p", schema={"type": "object"},
                  image=Image.new("RGB", (56, 56)))
    rep = asyncio.run(be.extract(req))
    assert rep.text == '{"a": "x"}' and rep.prompt_tokens == 321 and rep.ttft_ms <= rep.total_ms
    assert seen["response_format"]["type"] == "json_schema" and seen["temperature"] == 0
    assert seen["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    req.constrained = False
    asyncio.run(be.extract(req))
    assert "response_format" not in seen
