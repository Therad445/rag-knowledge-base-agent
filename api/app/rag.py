import logging
import time
from pathlib import Path

import requests
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.settings import app_config
from app.utils import mkdocs_url

logger = logging.getLogger(__name__)


class YandexOpenAIEmbeddings:
    def __init__(self, base_url: str, api_key: str, model: str, folder_id: str):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.folder_id = folder_id

    def _embed_one(self, text: str) -> list[float]:
        text = " ".join(text.split())
        backoffs = [1.0, 2.0, 4.0, 8.0]

        for i, delay in enumerate(backoffs, start=1):
            resp = requests.post(
                f"{self.base_url}/embeddings",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "OpenAI-Project": self.folder_id,
                },
                json={
                    "input": text,
                    "model": self.model,
                    "encoding_format": "float",
                },
                timeout=60,
            )

            if resp.status_code == 429:
                logger.warning(
                    "Embeddings rate limited (attempt %d/%d), sleeping %.1fs",
                    i,
                    len(backoffs),
                    delay,
                )
                time.sleep(delay)
                continue

            resp.raise_for_status()
            data = resp.json()
            return data["data"][0]["embedding"]

        raise RuntimeError("Embeddings API rate-limited too many times")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        result = []
        for idx, text in enumerate(texts, start=1):
            result.append(self._embed_one(text))
            if idx < len(texts):
                time.sleep(0.35)
        return result

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)

    def __call__(self, text: str) -> list[float]:
        return self.embed_query(text)


if app_config.EXTERNAL_EMB_URL and app_config.EXTERNAL_EMB_MODEL and app_config.EXTERNAL_EMB_API_KEY and app_config.YC_FOLDER_ID:
    embedder = YandexOpenAIEmbeddings(
        base_url=app_config.EXTERNAL_EMB_URL,
        model=app_config.EXTERNAL_EMB_MODEL,
        api_key=app_config.EXTERNAL_EMB_API_KEY,
        folder_id=app_config.YC_FOLDER_ID,
    )
else:
    embedder = HuggingFaceEmbeddings(
        model_name=app_config.EMB_MODEL,
        cache_folder=app_config.HF_HOME,
        encode_kwargs={"normalize_embeddings": True, "batch_size": 128},
    )


def load_md_docs(root: Path) -> list[Document]:
    docs = []
    for p in root.rglob("*.md"):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        rel = str(p.relative_to(root))
        title = None
        for line in txt.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
        meta = {"source": rel, "url": mkdocs_url(rel)}
        if title:
            meta["title"] = title
        docs.append(Document(page_content=txt, metadata=meta))
    return docs


def build_or_load() -> FAISS:
    started = time.perf_counter()
    app_config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    if (app_config.INDEX_DIR / "index.faiss").exists() and (
            app_config.INDEX_DIR / "index.pkl"
    ).exists():
        logger.info(
            "Vector store: loading existing index from %s", app_config.INDEX_DIR
        )
        vs = FAISS.load_local(
            str(app_config.INDEX_DIR), embedder, allow_dangerous_deserialization=True
        )
        logger.info(
            "Vector store: loaded existing index in %.2fs",
            time.perf_counter() - started,
        )
        return vs

    logger.info("Vector store: building new index from %s", app_config.DOCS_PATH)
    raw_docs = load_md_docs(app_config.DOCS_PATH)
    logger.info("Vector store: loaded %d markdown docs", len(raw_docs))
    if not raw_docs:
        raise RuntimeError(f"No markdown docs found in {app_config.DOCS_PATH}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=app_config.CHUNK_SIZE, chunk_overlap=app_config.CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(raw_docs)
    logger.info("Vector store: created %d chunks", len(chunks))
    if not chunks:
        raise RuntimeError("No chunks generated from markdown docs")

    logger.info("Vector store: creating FAISS index")
    vs = FAISS.from_documents(chunks, embedder)
    vs.save_local(str(app_config.INDEX_DIR))
    logger.info(
        "Vector store: index saved to %s in %.2fs",
        app_config.INDEX_DIR,
        time.perf_counter() - started,
    )
    return vs


def rag_retrieve(question: str, vs: FAISS) -> tuple[str, list[dict[str, str | None]]]:
    retriever = vs.as_retriever(search_kwargs={"k": app_config.K})
    docs = retriever.invoke(question)
    seen = set()
    citations = []
    for d in docs:
        src = d.metadata.get("source")
        title = d.metadata.get("title") or src
        url = d.metadata.get("url") or mkdocs_url(src)
        key = (src, title)
        if key not in seen:
            seen.add(key)
            citations.append({"source": src, "title": title, "url": url})
    context = "\n".join(
        f"SOURCE {d.metadata.get('source')} {d.metadata.get('title')}\n{d.page_content}"
        for d in docs
    )
    user_text = f"{context}\n{question}"
    return user_text, citations
