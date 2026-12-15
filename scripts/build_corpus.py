"""Build the slim runtime corpus and (optionally) the Pinecone vector index.

Reads the legacy chunk pickle (state_with_sources.pkl), writes
src/rag_project/corpus.jsonl (texts + citation metadata, no images), embeds
every chunk with the configured OpenRouter embedding model, and upserts the
vectors into the Pinecone index named by PINECONE_INDEX_NAME.

Usage (repo root):
    uv run python scripts/build_corpus.py                # corpus + Pinecone
    uv run python scripts/build_corpus.py --corpus-only  # corpus.jsonl only
    uv run python scripts/build_corpus.py --limit 100    # smoke test

Re-running is safe: upserts use chunk_id as the vector id (idempotent).
Free-tier embedding rate limits are handled with backoff; embed+upsert are
interleaved per batch so progress made before an interruption is kept in
Pinecone.
"""

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-8b:free")
EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"
CONTROL_PLANE = "https://api.pinecone.io"
DIMENSION = 4096


def load_chunks(pkl_path: Path) -> list[dict]:
    with open(pkl_path, "rb") as fh:
        state = pickle.load(fh)  # trusted local artifact
    docs = []
    for i, d in enumerate(state["chunks"]):
        m = d.metadata or {}
        docs.append(
            {
                "chunk_id": i,
                "text": d.page_content,
                "source": str(m.get("source", "")),
                "title": str(m.get("title", "")),
                "pages": str(m.get("pages", "")),
                "citation": str(m.get("citation", "")),
            }
        )
    return docs


def write_corpus(docs: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"wrote {out_path} ({len(docs)} chunks)")


def _embed_once(
    client: httpx.Client, api_key: str, texts: list[str]
) -> list[list[float]]:
    payload = {"model": EMBEDDING_MODEL, "input": texts}
    headers = {"Authorization": f"Bearer {api_key}"}
    for attempt in range(8):
        try:
            resp = client.post(EMBEDDINGS_URL, json=payload, headers=headers, timeout=180)
            if resp.status_code == 429:
                wait = min(15 * (2**attempt), 120)
                print(f"  embed rate-limited (429), sleeping {wait}s (attempt {attempt + 1})", flush=True)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            vectors = [row["embedding"] for row in sorted(data["data"], key=lambda r: r["index"])]
            if len(vectors[0]) != DIMENSION:
                raise RuntimeError(f"unexpected embedding dim {len(vectors[0])}, expected {DIMENSION}")
            return vectors
        except httpx.HTTPStatusError:
            if attempt == 7:
                raise
            time.sleep(min(10 * (2**attempt), 60))
    raise RuntimeError("embedding failed after retries (rate limited)")


def embed_batch(
    client: httpx.Client, api_key: str, texts: list[str], chunk_ids: list[int]
) -> list[list[float] | None]:
    """Batch embed; on a batch-level failure (e.g. one bad chunk -> 422),
    fall back to per-document embeds and return None for failures."""
    try:
        return _embed_once(client, api_key, texts)
    except httpx.HTTPStatusError as exc:
        print(f"  batch embed failed ({exc.response.status_code}), retrying per-document", flush=True)
        out: list[list[float] | None] = []
        for cid, text in zip(chunk_ids, texts):
            try:
                out.append(_embed_once(client, api_key, [text])[0])
            except Exception as err:
                print(f"  SKIP chunk {cid}: {type(err).__name__}: {str(err)[:120]}", flush=True)
                out.append(None)
        return out


class Pinecone:
    def __init__(self, api_key: str, index_name: str, namespace: str):
        self.key = api_key
        self.name = index_name
        self.namespace = namespace
        self.client = httpx.Client(timeout=120)
        self.host = self._ensure_index()

    def _headers(self) -> dict:
        return {
            "Api-Key": self.key,
            "Content-Type": "application/json",
            "X-Pinecone-Api-Version": "2026-10",
        }

    def _describe(self) -> dict | None:
        r = self.client.get(f"{CONTROL_PLANE}/indexes/{self.name}", headers=self._headers())
        return r.json() if r.status_code == 200 else None

    def _ensure_index(self) -> str:
        info = self._describe()
        if info is None:
            print(f"index {self.name!r} not found, creating dense {DIMENSION}d cosine...")
            body = {
                "name": self.name,
                "deployment": {"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
                "schema": {"fields": {"_values": {"type": "dense_vector", "dimension": DIMENSION, "metric": "cosine"}}},
                "deletion_protection": "disabled",
            }
            r = self.client.post(f"{CONTROL_PLANE}/indexes", json=body, headers=self._headers())
            r.raise_for_status()
            info = self._describe()
        fields = ((info or {}).get("schema") or {}).get("fields") or {}
        dense = fields.get("_values") or {}
        if dense.get("dimension") != DIMENSION or dense.get("metric") != "cosine":
            raise SystemExit(
                f"index {self.name!r} schema is {json.dumps(fields)} — expected a dense_vector "
                f"'_values' field with dimension={DIMENSION}, metric='cosine'. "
                "Recreate it as a plain dense vector index (see README) and re-run."
            )
        for _ in range(60):
            info = self._describe()
            if info and (info.get("status") or {}).get("ready"):
                print(f"index ready: host={info['host']}")
                return info["host"]
            time.sleep(5)
        raise SystemExit("index did not become ready in time")

    def upsert(self, vectors: list[dict]) -> None:
        url = f"https://{self.host}/vectors/upsert?namespace={self.namespace}"
        for attempt in range(4):
            r = self.client.post(url, json={"vectors": vectors}, headers={"Api-Key": self.key, "Content-Type": "application/json"})
            if r.status_code == 200:
                return
            print(f"  upsert failed {r.status_code}: {r.text[:200]} (attempt {attempt + 1})", flush=True)
            time.sleep(10 * (attempt + 1))
        raise RuntimeError("pinecone upsert failed")

    def stats(self) -> dict:
        r = self.client.post(
            f"https://{self.host}/describe_index_stats",
            json={"namespace": self.namespace},
            headers={"Api-Key": self.key, "Content-Type": "application/json"},
        )
        r.raise_for_status()
        return r.json()

    def wait_for_count(self, expected: int, timeout_s: int = 600) -> None:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            stats = self.stats()
            ns = (stats.get("namespaces") or {}).get(self.namespace) or {}
            count = ns.get("vectorCount", stats.get("totalVectorCount", 0))
            print(f"  pinecone vectors in {self.namespace!r}: {count}/{expected}", flush=True)
            if count >= expected:
                return
            time.sleep(15)
        print("WARNING: timed out waiting for vector count (events may lag; re-run stats later)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default=str(ROOT / "state_with_sources.pkl"))
    ap.add_argument("--out", default=str(ROOT / "src" / "rag_project" / "corpus.jsonl"))
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0, help="only embed/upsert the first N chunks (smoke test)")
    ap.add_argument("--namespace", default=os.getenv("PINECONE_NAMESPACE", "papers"))
    ap.add_argument("--corpus-only", action="store_true", help="write corpus.jsonl, skip Pinecone")
    args = ap.parse_args()

    docs = load_chunks(Path(args.pkl))
    write_corpus(docs, Path(args.out))
    if args.corpus_only:
        return 0

    openrouter_key = os.getenv("OPENROUTER_API_KEY", "")
    pinecone_key = os.getenv("PINECONE_API_KEY", "")
    index_name = os.getenv("PINECONE_INDEX_NAME", "")
    if not (openrouter_key and pinecone_key and index_name):
        raise SystemExit("OPENROUTER_API_KEY, PINECONE_API_KEY and PINECONE_INDEX_NAME must be set in .env")

    todo = docs[: args.limit] if args.limit else docs
    pc = Pinecone(pinecone_key, index_name, args.namespace)
    print(f"PINECONE_INDEX_HOST=https://{pc.host}")

    # Resume: batches upsert sequentially from chunk 0, so the current vector
    # count is a safe prefix offset for an interrupted run.
    try:
        existing = (pc.stats().get("namespaces") or {}).get(args.namespace, {}).get("vectorCount", 0)
    except Exception:
        existing = 0
    offset = existing if 0 < existing < len(todo) else 0
    if offset:
        print(f"resuming from chunk {offset} ({existing} vectors already in Pinecone)")
    print(f"embedding+upserting {len(todo) - offset} chunks (batch={args.batch_size}, model={EMBEDDING_MODEL})")

    skipped: list[int] = []
    with httpx.Client() as client:
        for start in range(offset, len(todo), args.batch_size):
            batch = todo[start : start + args.batch_size]
            vectors = embed_batch(
                client, openrouter_key, [d["text"] for d in batch], [d["chunk_id"] for d in batch]
            )
            ready = []
            for d, vec in zip(batch, vectors):
                if vec is None:
                    skipped.append(d["chunk_id"])
                    continue
                ready.append(
                    {
                        "id": str(d["chunk_id"]),
                        "values": vec,
                        "metadata": {
                            "chunk_id": d["chunk_id"],
                            "source": d["source"],
                            "title": d["title"],
                            "pages": d["pages"],
                            "citation": d["citation"],
                        },
                    }
                )
            if ready:
                pc.upsert(ready)
            print(f"  upserted {start + len(batch)}/{len(todo)}", flush=True)
            time.sleep(3)
    if skipped:
        print(f"WARNING skipped {len(skipped)} chunks (embed failed): {skipped[:20]}")

    pc.wait_for_count(len(todo))
    print("done. Set PINECONE_INDEX_HOST in .env / Vercel env:")
    print(f"PINECONE_INDEX_HOST=https://{pc.host}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
