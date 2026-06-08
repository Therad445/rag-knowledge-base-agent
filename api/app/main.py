import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.rag import build_or_load, rag_retrieve
from app.settings import app_config
from app.utils import build_sse_stream, sources_block

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

local_llm = ChatOpenAI(
    base_url=app_config.LOCAL_BASE_URL,
    model=app_config.LOCAL_MODEL,
    api_key=app_config.LOCAL_API_KEY,  # pyright: ignore[reportArgumentType]
    temperature=0.2,
)
external_llm = ChatOpenAI(
    base_url=app_config.EXTERNAL_BASE_URL,
    model=app_config.EXTERNAL_MODEL,
    api_key=app_config.EXTERNAL_API_KEY,
    temperature=0.2,
    default_headers={"OpenAI-Project": app_config.YC_FOLDER_ID} if app_config.YC_FOLDER_ID else None,
)

models_map = {
    app_config.MODEL_OLLAMA_ID: local_llm,
    app_config.MODEL_EXTERNAL_ID: external_llm,
}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info("Startup: initializing vector store")
    app.state.vectorstore = build_or_load()
    logger.info("Startup: vector store is ready")
    yield


app = FastAPI(title="KB RAG API", lifespan=lifespan)


class ChatIn(BaseModel):
    question: str


@app.get("/health")
def health() -> dict[str, bool]:
    return {"ok": True}


@app.post("/reindex")
def reindex(req: Request) -> dict[str, bool]:
    logger.info("Reindex: rebuilding vector store")
    if app_config.INDEX_DIR.exists():
        removed = 0
        for f in app_config.INDEX_DIR.iterdir():
            if f.is_file():
                f.unlink()
                removed += 1
        logger.info("Reindex: removed %d index files", removed)
    req.app.state.vectorstore = build_or_load()
    logger.info("Reindex: vector store rebuilt")
    return {"ok": True}


@app.post("/chat")
def chat(body: ChatIn, req: Request) -> dict[str, object]:
    user_text, cites = rag_retrieve(body.question, req.app.state.vectorstore)
    prompt = f"{app_config.PROMPT}\n{user_text}"
    resp = local_llm.invoke(prompt)
    return {"answer": resp.content, "citations": cites}


@app.get("/v1/models")
def v1_models() -> dict[str, object]:
    return {
        "object": "list",
        "data": [
            {
                "id": app_config.MODEL_OLLAMA_ID,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local",
            },
            {
                "id": app_config.MODEL_EXTERNAL_ID,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "external",
            },
        ],
    }


@app.post("/v1/chat/completions", response_model=None)
async def v1_chat_completions(req: Request):
    payload = await req.json()
    message_history = payload.get("messages", [])
    stream = payload.get("stream", True)
    chosen_model = payload.get("model") or app_config.MODEL_OLLAMA_ID

    question = ""
    for m in reversed(message_history):
        if m.get("role") == "user":
            question = m.get("content", "")
            break

    started = time.time()
    user_text, cites = rag_retrieve(question, req.app.state.vectorstore)
    messages = [
        {"role": "system", "content": app_config.PROMPT},
        {"role": "user", "content": user_text},
    ]
    model = models_map.get(chosen_model) or local_llm

    if not stream:
        answer = model.invoke(messages).content
        answer = (
            str(answer)
            + "\n"
            + sources_block(cites)
            + f"\n_{time.time() - started:.2f}s_"
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": chosen_model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
        }

    body = build_sse_stream(model, messages, chosen_model, cites, started)

    return StreamingResponse(
        body,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8081)
