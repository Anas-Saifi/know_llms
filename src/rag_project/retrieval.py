"""Hybrid retrieval: multi-query -> dense+BM25 ensemble -> RRF -> Cohere rerank.

All heavy objects (embeddings, Chroma store, BM25 index, reranker, chat
model) are built lazily on first use via :func:`get_bundle`, so importing
this module is cheap and does not require API keys or corpus artifacts.
"""

import asyncio
import hashlib
import logging
import pickle
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from langchain_chroma import Chroma
from langchain_cohere import CohereRerank
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel, Field

from .config import get_settings

try:  # LangChain 1.x split retrievers into langchain-classic.
    from langchain_classic.retrievers import EnsembleRetriever
except ImportError:  # pragma: no cover
    from langchain_core.retrievers import EnsembleRetriever  # type: ignore

logger = logging.getLogger(__name__)


class MultiQueryOutput(BaseModel):
    queries: List[str] = Field(description="5 variations of queries")


@dataclass
class RetrievalBundle:
    ensemble_retriever: EnsembleRetriever
    reranker: CohereRerank


_bundle: Optional[RetrievalBundle] = None
_chat_llm: Optional[ChatOpenAI] = None


def get_chat_llm() -> ChatOpenAI:
    """Shared OpenRouter chat model (used for multi-query expansion)."""
    global _chat_llm
    if _chat_llm is None:
        settings = get_settings()
        if not settings.openrouter_api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not configured; set it in the environment or .env"
            )
        _chat_llm = ChatOpenAI(
            model=settings.chat_model,
            temperature=0,
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
        )
    return _chat_llm


def _embedding_model() -> OpenAIEmbeddings:
    settings = get_settings()
    if not settings.openrouter_api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not configured; set it in the environment or .env"
        )
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        base_url=settings.openrouter_base_url,
        api_key=settings.openrouter_api_key,
        check_embedding_ctx_length=False,
    )


def _load_bm25_retriever() -> BM25Retriever:
    """Build the BM25 index from the chunk pickle, preserving citation metadata."""
    settings = get_settings()
    pkl_path = Path(settings.resolved_state_pkl)
    with open(pkl_path, "rb") as fh:
        state = pickle.load(fh)  # trusted local artifact produced by ingestion
    docs = []
    for i, d in enumerate(state["chunks"]):
        m = d.metadata or {}
        docs.append(
            Document(
                page_content=d.page_content,
                metadata={
                    "chunk_id": m.get("chunk_id", i),
                    "source": str(m.get("source", "")),
                    "title": str(m.get("title", "")),
                    "pages": str(m.get("pages", "")),
                    "citation": str(m.get("citation", "")),
                },
            )
        )
    retriever = BM25Retriever.from_documents(documents=docs)
    retriever.k = 3
    return retriever


def get_bundle() -> RetrievalBundle:
    global _bundle
    if _bundle is not None:
        return _bundle
    settings = get_settings()
    if not settings.openrouter_api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not configured; set it in the environment or .env"
        )
    db = Chroma(
        collection_name="rag",
        persist_directory=str(settings.chroma_dir),
        embedding_function=_embedding_model(),
        collection_metadata={"hnsw:space": "cosine"},
    )
    dense_retriever = db.as_retriever(search_kwargs={"k": 3})
    bm25_retriever = _load_bm25_retriever()
    ensemble = EnsembleRetriever(
        retrievers=[dense_retriever, bm25_retriever], weights=[0.7, 0.3]
    )
    reranker_kwargs = {}
    if settings.cohere_api_key:
        reranker_kwargs["cohere_api_key"] = settings.cohere_api_key
    reranker = CohereRerank(
        model="rerank-v3.5", top_n=settings.rerank_top_n, **reranker_kwargs
    )
    _bundle = RetrievalBundle(ensemble_retriever=ensemble, reranker=reranker)
    return _bundle


_MULTI_QUERY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful agent in a rag application\n"
            "Your task is to create 5 variations of the user query\n"
            "It must convey the same meaning but with different words\n",
        ),
        ("human", "query: {query}\n"),
    ]
)


async def multi_query(query: str) -> List[str]:
    """LLM paraphrases of the query. Falls back to [] (original only) on failure."""
    try:
        chain = (
            _MULTI_QUERY_PROMPT
            | get_chat_llm().with_structured_output(MultiQueryOutput)
        ).with_retry(stop_after_attempt=3, wait_exponential_jitter=True)
        response = await chain.ainvoke({"query": query})
        variations = [q.strip() for q in response.queries if q and q.strip()]
        return variations[:5]
    except Exception as exc:  # free models are flaky; original query still runs
        logger.warning("multi_query failed, falling back to original query: %s", exc)
        return []


def build_query_variations(query: str, variations: List[str]) -> List[str]:
    """Original query first, then unique paraphrases (case-insensitive dedupe)."""
    seen = {query.strip().lower()}
    queries = [query]
    for v in variations:
        key = v.strip().lower()
        if key and key not in seen:
            seen.add(key)
            queries.append(v.strip())
    return queries


async def hybrid_search(query_variations: List[str]) -> List[List[Document]]:
    bundle = get_bundle()
    results: List[List[Document]] = []
    for query in query_variations:
        # Ensemble/BM25 invoke is sync CPU+network work; keep it off the loop.
        chunks = await asyncio.to_thread(bundle.ensemble_retriever.invoke, query)
        results.append(list(chunks))
    return results


def _doc_key(doc: Document):
    cid = (doc.metadata or {}).get("chunk_id")
    if cid is not None:
        return ("chunk", cid)
    digest = hashlib.sha256(doc.page_content.encode("utf-8", "ignore")).hexdigest()[:16]
    return ("text", digest)


def rrf_fuse(result_lists, k: int = 60) -> List[Document]:
    scores = defaultdict(float)
    by_id = {}
    for docs in result_lists:
        for rank, d in enumerate(docs):
            key = _doc_key(d)
            scores[key] += 1 / (k + rank + 1)
            # Prefer the copy carrying citation metadata (dense docs have it,
            # and BM25 docs now preserve it too).
            existing = by_id.get(key)
            if existing is None or _citation_score(d) > _citation_score(existing):
                by_id[key] = d
    ranked = sorted(scores, key=scores.get, reverse=True)
    return [by_id[c] for c in ranked]


def _citation_score(doc: Document) -> int:
    m = doc.metadata or {}
    return sum(1 for f in ("citation", "title", "pages") if m.get(f))


async def reranker(retrieved_docs, query):
    bundle = get_bundle()
    return await asyncio.to_thread(
        bundle.reranker.compress_documents, retrieved_docs, query
    )


def _meta_str(doc: Document, field: str) -> str:
    value = (doc.metadata or {}).get(field)
    return str(value) if value not in (None, "") else ""


async def retrieval_pipeline_async(query: str) -> List[dict]:
    """Full pipeline. Returns context dicts with citation metadata attached.

    Each item: {"chunk_id", "docs" (full text), "title", "citation",
    "pages", "source" (legacy human-readable list)}.
    """
    variations = await multi_query(query)
    queries = build_query_variations(query, variations)
    hybrid_chunks = await hybrid_search(queries)
    fused = rrf_fuse(hybrid_chunks)
    settings = get_settings()
    try:
        final_docs = await reranker(fused, query)
    except Exception as exc:  # reranker is optional polish; never fail the turn on it
        logger.warning("reranking failed, using fused results: %s", exc)
        final_docs = fused[: settings.rerank_top_n]

    final_context = []
    for doc in final_docs:
        title = _meta_str(doc, "title")
        citation = _meta_str(doc, "citation")
        pages = _meta_str(doc, "pages")
        source = [
            f"citation: {citation}" if citation else "citation: not available",
            f"title: {title}" if title else "title: not available",
            f"pages: {pages}" if pages else "pages: not available",
        ]
        final_context.append(
            {
                "chunk_id": (doc.metadata or {}).get("chunk_id"),
                "docs": doc.page_content,
                "title": title,
                "citation": citation,
                "pages": pages,
                "source": source,
            }
        )
    return final_context


def retrieval_pipeline(query: str) -> List[dict]:
    """Synchronous wrapper kept for the CLI/supplementary scripts."""
    return asyncio.run(retrieval_pipeline_async(query))


if __name__ == "__main__":
    result = retrieval_pipeline("What are the most common techniques for token generation")
    print(result)
