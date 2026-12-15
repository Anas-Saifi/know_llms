"""Hybrid retrieval: multi-query -> Pinecone dense + local BM25 -> RRF -> Cohere rerank.

Dense vectors live in Pinecone (queried over REST via httpx — no SDK, keeping
the deployment bundle small); chunk texts and citation metadata live in the
local slim corpus (``corpus.jsonl``, produced by ``scripts/build_corpus.py``)
used for BM25 and for hydrating dense hits. Per query, dense (Pinecone,
top_k=3) and BM25 (top_k=3) results are fused with a 0.7/0.3 weighted
reciprocal-rank score, mirroring the previous EnsembleRetriever setup; the
per-query lists are then RRF-fused across query variations and reranked to
the top 8. A Pinecone outage degrades to BM25-only instead of failing the
turn. All heavy objects are built lazily on first use, so importing this
module is cheap and does not require API keys or corpus artifacts.
"""

import asyncio
import json
import logging
import re
import threading
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import httpx
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from .config import get_settings

logger = logging.getLogger(__name__)

DENSE_K = 3
BM25_K = 3
DENSE_WEIGHT = 0.7
BM25_WEIGHT = 0.3
RRF_K = 60


class MultiQueryOutput(BaseModel):
    queries: List[str] = Field(description="5 variations of queries")


@dataclass
class Corpus:
    """Local chunk texts + citation metadata, indexed by chunk_id."""

    docs: dict  # chunk_id -> {"text", "source", "title", "pages", "citation"}
    order: list  # chunk_ids in corpus order (aligned with bm25 index rows)
    bm25: BM25Okapi


_corpus: Optional[Corpus] = None
_corpus_lock = threading.Lock()
_chat_llm: Optional[ChatOpenAI] = None
_embeddings: Optional[OpenAIEmbeddings] = None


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
    global _embeddings
    if _embeddings is None:
        settings = get_settings()
        if not settings.openrouter_api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not configured; set it in the environment or .env"
            )
        _embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
            check_embedding_ctx_length=False,
        )
    return _embeddings


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def get_corpus() -> Corpus:
    """Load corpus.jsonl and build the in-memory BM25 index (once, lazily)."""
    global _corpus
    if _corpus is not None:
        return _corpus
    with _corpus_lock:
        if _corpus is not None:
            return _corpus
        settings = get_settings()
        path = Path(settings.corpus_path)
        docs: dict = {}
        order: list = []
        tokenized: list = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cid = int(rec["chunk_id"])
                docs[cid] = {
                    "text": rec.get("text", ""),
                    "source": str(rec.get("source", "")),
                    "title": str(rec.get("title", "")),
                    "pages": str(rec.get("pages", "")),
                    "citation": str(rec.get("citation", "")),
                }
                order.append(cid)
                tokenized.append(_tokenize(docs[cid]["text"]))
        _corpus = Corpus(docs=docs, order=order, bm25=BM25Okapi(tokenized))
        logger.info("loaded corpus: %d chunks from %s", len(docs), path)
        return _corpus


def _as_result_doc(chunk_id: int, corpus: Corpus) -> Optional[dict]:
    rec = corpus.docs.get(chunk_id)
    if rec is None:
        return None
    return {
        "chunk_id": chunk_id,
        "docs": rec["text"],
        "title": rec["title"],
        "citation": rec["citation"],
        "pages": rec["pages"],
    }


def _pinecone_host() -> Optional[str]:
    settings = get_settings()
    host = settings.pinecone_index_host
    if not host:
        return None
    host = host.strip().rstrip("/")
    return host if host.startswith("http") else f"https://{host}"


async def _dense_topk(query: str, corpus: Corpus) -> List[dict]:
    """Pinecone dense search (top_k=DENSE_K), hydrated from the local corpus.

    Returns [] on any failure (missing config, embedding/Pinecone errors) so
    the caller degrades to BM25-only instead of failing the turn.
    """
    settings = get_settings()
    host = _pinecone_host()
    if not host or not settings.pinecone_api_key:
        logger.warning("pinecone not configured (PINECONE_INDEX_HOST / PINECONE_API_KEY); BM25-only")
        return []
    try:
        vector = await asyncio.to_thread(_embedding_model().embed_query, query)
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"{host}/query",
                headers={"Api-Key": settings.pinecone_api_key, "Content-Type": "application/json"},
                json={
                    "namespace": settings.pinecone_namespace,
                    "topK": DENSE_K,
                    "vector": vector,
                    "includeMetadata": True,
                },
            )
            resp.raise_for_status()
            matches = resp.json().get("matches") or []
    except Exception as exc:
        logger.warning("pinecone dense search failed, BM25-only: %s", exc)
        return []
    results = []
    for m in matches:
        cid = (m.get("metadata") or {}).get("chunk_id", m.get("id"))
        try:
            doc = _as_result_doc(int(cid), corpus)
        except (TypeError, ValueError):
            continue
        if doc is not None:
            results.append(doc)
    return results


def _bm25_topk(query: str, corpus: Corpus) -> List[dict]:
    scores = corpus.bm25.get_scores(_tokenize(query))
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:BM25_K]
    results = []
    for i in top_idx:
        doc = _as_result_doc(corpus.order[i], corpus)
        if doc is not None:
            results.append(doc)
    return results


def _weighted_fuse(ranked_lists: List[List[dict]], weights: List[float]) -> List[dict]:
    """Weighted reciprocal-rank fusion (mirrors the old EnsembleRetriever)."""
    scores: dict = defaultdict(float)
    by_id: dict = {}
    for docs, weight in zip(ranked_lists, weights):
        for rank, d in enumerate(docs):
            cid = d["chunk_id"]
            scores[cid] += weight / (RRF_K + rank + 1)
            by_id.setdefault(cid, d)
    ranked = sorted(scores, key=scores.get, reverse=True)
    return [by_id[c] for c in ranked]


_MULTi_QUERY_PROMPT = ChatPromptTemplate.from_messages(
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
            _MULTi_QUERY_PROMPT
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


async def hybrid_search(query_variations: List[str]) -> List[List[dict]]:
    corpus = get_corpus()
    results: List[List[dict]] = []
    for query in query_variations:
        dense = await _dense_topk(query, corpus)
        bm25 = await asyncio.to_thread(_bm25_topk, query, corpus)
        results.append(_weighted_fuse([dense, bm25], [DENSE_WEIGHT, BM25_WEIGHT]))
    return results


def rrf_fuse(result_lists: List[List[dict]], k: int = RRF_K) -> List[dict]:
    scores: dict = defaultdict(float)
    by_id: dict = {}
    for docs in result_lists:
        for rank, d in enumerate(docs):
            cid = d["chunk_id"]
            scores[cid] += 1 / (k + rank + 1)
            by_id.setdefault(cid, d)
    ranked = sorted(scores, key=scores.get, reverse=True)
    return [by_id[c] for c in ranked]


async def _cohere_rerank(docs: List[dict], query: str, top_n: int) -> List[dict]:
    settings = get_settings()
    if not settings.cohere_api_key:
        return docs[:top_n]
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            "https://api.cohere.com/v2/rerank",
            headers={
                "Authorization": f"Bearer {settings.cohere_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "rerank-v3.5",
                "query": query,
                "documents": [d["docs"] for d in docs],
                "top_n": top_n,
            },
        )
        resp.raise_for_status()
        results = resp.json().get("results") or []
    ranked = sorted(results, key=lambda r: r.get("index", 0))
    return [docs[r["index"]] for r in ranked if 0 <= r.get("index", -1) < len(docs)][:top_n]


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
        final_docs = await _cohere_rerank(fused, query, settings.rerank_top_n)
    except Exception as exc:  # reranker is optional polish; never fail the turn on it
        logger.warning("reranking failed, using fused results: %s", exc)
        final_docs = fused[: settings.rerank_top_n]

    final_context = []
    for doc in final_docs:
        title = doc.get("title") or ""
        citation = doc.get("citation") or ""
        pages = doc.get("pages") or ""
        source = [
            f"citation: {citation}" if citation else "citation: not available",
            f"title: {title}" if title else "title: not available",
            f"pages: {pages}" if pages else "pages: not available",
        ]
        final_context.append(
            {
                "chunk_id": doc.get("chunk_id"),
                "docs": doc.get("docs", ""),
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
