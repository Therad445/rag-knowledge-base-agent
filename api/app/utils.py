import json
import time
import uuid
from collections.abc import Iterator
from itertools import chain
from typing import Any

from app.settings import app_config


def mkdocs_url(source: str | None) -> str | None:
    if not source:
        return None
    p = source.replace("\\", "/")
    if p.endswith(".md"):
        p = p[:-3]
    if p == "index":
        path = ""
    elif p.endswith("/index"):
        path = p[: -len("/index")]
    else:
        path = p
    return app_config.DOCS_WEB_URL.rstrip("/") + "/" + path.lstrip("/")


def sources_block(cites: list[dict[str, str | None]]) -> str:
    if not cites:
        return ""
    lines = []
    for c in cites:
        label = c.get("title") or c.get("source") or "source"
        url = c.get("url") or mkdocs_url(c.get("source"))
        lines.append(f"- [{label}]({url})" if url else f"- {label}")
    return "\n".join(lines)


def build_sse_stream(
    model: Any,
    messages: list[dict[str, str]],
    chosen_model: str,
    cites: list[dict[str, str | None]],
    started: float,
) -> Iterator[str]:
    cid = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    first = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": chosen_model,
        "choices": [
            {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
        ],
    }
    stream_chunks = (
        f"data: {
            json.dumps(
                {
                    'id': cid,
                    'object': 'chat.completion.chunk',
                    'created': created,
                    'model': chosen_model,
                    'choices': [
                        {
                            'index': 0,
                            'delta': {'content': chunk.content},
                            'finish_reason': None,
                        }
                    ],
                },
                ensure_ascii=False,
            )
        }\n\n"
        for chunk in model.stream(messages)
        if chunk.content
    )
    tail = "\n" + sources_block(cites) + f"\n_{time.time() - started:.2f}s_"
    tail_event = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": chosen_model,
        "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": None}],
    }
    end_event = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": chosen_model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    return chain(
        [f"data: {json.dumps(first, ensure_ascii=False)}\n\n"],
        stream_chunks,
        [
            f"data: {json.dumps(tail_event, ensure_ascii=False)}\n\n",
            f"data: {json.dumps(end_event, ensure_ascii=False)}\n\n",
            "data: [DONE]\n\n",
        ],
    )
