# Know LLMs

A retrieval-augmented chatbot that answers questions about large language
models and NLP, grounded in a corpus of ~49 arXiv papers with verifiable
citations. Anonymous users can chat immediately; signing up with Clerk
saves the conversation and syncs chat history across devices.

- **Backend:** FastAPI + LangGraph (async, token-streaming over SSE)
- **Frontend:** Next.js (App Router) + Tailwind v4 + shadcn/ui, in `frontend/`
- **Retrieval:** multi-query expansion → hybrid dense (Pinecone) + BM25 →
  reciprocal-rank fusion → Cohere rerank (top 8)
- **Evaluation:** DeepEval harness over 85 cases / 107 turns — see
  [Evaluation](#evaluation) and the report linked from the sidebar

## Quick start

Prerequisites: Python ≥ 3.12 with [uv](https://docs.astral.sh/uv/), Node 20+,
and API keys for [OpenRouter](https://openrouter.ai),
[Cohere](https://cohere.com), and [Pinecone](https://pinecone.io) (a dense
index whose dimension matches the embedding model — 4096 for the default;
see `scripts/build_corpus.py`). A Clerk application is only needed for saved
chats.

### 1. Backend

```bash
uv sync
cp .env.example .env     # fill in OPENROUTER_API_KEY, COHERE_API_KEY, PINECONE_*, Clerk vars
uv run rag-api           # http://localhost:8000 (docs at /docs)
```

### 2. Frontend (new terminal)

```bash
cd frontend
npm install
cp .env.example .env.local   # set NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY
npm run dev                  # http://localhost:3000
```

Open <http://localhost:3000>. In the Clerk dashboard, allow the redirect
origin `http://localhost:3000` (or your production domain).

### Environment variables

Backend (root `.env`):

| Variable | Required | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | Yes | Chat + embedding models (free-tier defaults, overridable via `CHAT_MODEL` / `EMBEDDING_MODEL`) |
| `COHERE_API_KEY` | Yes | `rerank-v3.5` reranking |
| `CLERK_ISSUER` | Saved chats only | e.g. `https://<instance>.clerk.accounts.dev` |
| `CLERK_JWKS_URL` | Saved chats only | `https://<instance>.clerk.accounts.dev/.well-known/jwks.json` |
| `CLERK_SECRET_KEY` | No | Reserved for Clerk Backend API / webhooks; JWT verification uses JWKS |
| `DATABASE_URL` | No | Defaults to SQLite at `data/app.db` (created on startup) |
| `CORS_ORIGINS` | No | Defaults to `http://localhost:3000` |
| `PINECONE_API_KEY` | Yes | Dense vector store (no SDK — queried over REST) |
| `PINECONE_INDEX_HOST` | Yes | Index data-plane host, e.g. `https://<index>-<project>.svc.<env>.pinecone.io` (printed by `scripts/build_corpus.py`) |
| `PINECONE_NAMESPACE` | No | Defaults to `papers` |
| `CORPUS_PATH` | No | Local slim corpus (chunk texts + citations for BM25), defaults to `src/rag_project/corpus.jsonl` |
| `DEV_USER_ID` | No | Local dev only: act as this user without a Clerk token — never in production |

Frontend (`frontend/.env.local`): `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY`
(from the Clerk dashboard) and `NEXT_PUBLIC_API_BASE_URL` (default:
same-origin `""`, which is what Vercel's multi-service rewrites expect;
set it to `http://localhost:8000` only for local dev against a separately
running backend). The Clerk secret key must never appear in frontend code.

## How it works

### Agent (LangGraph)

```
validate query is LLM/NLP-related
  → rewrite follow-ups into standalone queries
  → (reuse prior context in the CLI, otherwise retrieve)
  → generate a grounded, streaming answer with deterministic citations
```

Out-of-scope questions get a fixed refusal. Generation streams plain text
while validation/rewrite steps use structured outputs with retries
(free-tier models are flaky). Sources shown in the UI come from retrieved
chunk metadata (title / citation / pages), not from the LLM.

### Retrieval pipeline

1. **Multi-query:** the original query plus up to 5 LLM paraphrases
2. **Hybrid search per query:** Pinecone dense search (OpenAI-compatible
   embeddings via OpenRouter, cosine, top_k=3) ensembled with local BM25
   over `corpus.jsonl` (k=3), weighted 0.7 / 0.3. If Pinecone is
   unreachable the turn degrades to BM25-only instead of failing.
3. **RRF fusion** across queries
4. **Cohere rerank** to the top 8 chunks (falls back to fused results if
   reranking fails)

### Streaming protocol (SSE)

Both chat endpoints stream `text/event-stream` with these events:
`status` (`validating` / `rewriting` / `searching` / `generating`) →
`citations` → `token` (repeated) → `done` (full response + citations) or
`error`.

## API reference

| Method & path | Auth | Description |
|---|---|---|
| `GET /health` | — | Liveness |
| `GET /ready` | — | DB + retrieval readiness |
| `POST /api/v1/guest/chat/stream` | — | Stateless guest chat; body `{messages: [{role, content}]}` |
| `POST /api/v1/chats` | Clerk | Create a saved chat |
| `GET /api/v1/chats` | Clerk | List the caller's chats (sidebar) |
| `POST /api/v1/chats/import` | Clerk | Claim a guest transcript into the account after sign-up |
| `GET /api/v1/chats/{id}/messages` | Clerk | Load one chat's history (404 if not owned) |
| `DELETE /api/v1/chats/{id}` | Clerk | Delete a chat |
| `POST /api/v1/chats/{id}/messages/stream` | Clerk | Stream a reply in a saved chat; body `{content}` |

Identity is derived only from the verified Clerk JWT (`sub` claim) —
clients never supply a user ID. Guest endpoints are rate-limited per IP;
saved endpoints per user; generation concurrency is capped by a semaphore.

## Frontend features

- Guest mode with in-memory transcript; after the first answer, a
  "Sign up to save this chat" banner opens the Clerk sign-up **modal**
  (no reload, so the transcript can be claimed into the new account)
- Signed-in sidebar: grouped (Today / Previous 7 days / Older),
  searchable, deletable chat history; `<UserButton />` account menu
- **Evaluation Report card** above the user card in the sidebar, linking
  to the evaluation PDF (see below)
- Markdown answers, expandable source citations, live stage indicator,
  Stop button, suggested prompts, dark/light themes, responsive layout

## Deployment (Vercel)

One Vercel project deploys both services from `vercel.json`:

| Service | Root | Framework | Public paths |
|---|---|---|---|
| `app` | `.` | FastAPI (`app.py` shim → `rag_project.api.main:app`) | `/api/*`, `/health`, `/ready` |
| `frontend` | `frontend/` | Next.js | everything else (`/(.*)` catch-all, last) |

The browser calls the backend **same-origin** at `/api/*`, so
`NEXT_PUBLIC_API_BASE_URL` must be **unset** in Vercel production (set it
only for local dev against a separate backend). Because those calls
originate in the browser — and service bindings only work in server-side
functions at runtime — no binding is declared; the backend is exposed
publicly under `/api/*` instead of staying internal behind a proxy.
Set the project env vars in Vercel (`OPENROUTER_API_KEY`, `COHERE_API_KEY`,
`PINECONE_API_KEY`, `PINECONE_INDEX_HOST`, `CLERK_ISSUER`, `CLERK_JWKS_URL`,
`NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY`, and `TRUST_PROXY_HEADERS=true` so guest rate limiting keys on the real client IP
behind Vercel's proxy). Locally, `vercel dev` from the repo root runs both
services together. The runtime corpus is small and tracked
(`src/rag_project/corpus.jsonl`, ~7 MB) while dense vectors live in
Pinecone, so both CLI (`vercel deploy`) and Git-connected deployments work;
`.vercelignore` / the backend function's `excludeFiles` keep the source
PDFs and local data out of the upload/bundle.

Caveats for a functional deployment:

- Set `PINECONE_API_KEY` and `PINECONE_INDEX_HOST` in the Vercel project
  env (the index must be populated — run `scripts/build_corpus.py` once).
  Without them the backend degrades to BM25-only. Eval/notebook-only
  packages (`deepeval`, `unstructured`, …) live in the optional `tools`
  extra and are not installed by Vercel.
- On Vercel the default SQLite DB falls back to ephemeral `/tmp`
  storage — saved chats won't persist across instances. Set
  `DATABASE_URL` to an external database (install its driver, e.g.
  `asyncpg` for Postgres) for durable history.
- The backend function's `maxDuration` is 60 s (see `vercel.json`),
  sized for long streaming answers.

## Evaluation

`src/rag_project/evaluation_pipeline.py` scores the agent with DeepEval
(9 metrics: answer relevancy, faithfulness, contextual
precision/recall/relevancy, correctness, rewrite quality, turn relevancy,
conversation completeness) plus deterministic checks (validation
accuracy, keyword recall, latency):

```bash
uv sync --extra tools   # evaluation/notebook deps are an optional extra
uv run python -m rag_project.evaluation_pipeline --out eval_runs/run1
# useful flags: --metrics faithfulness,correctness | --limit 10 | --tag multi_turn
#               --from-results eval_runs/run1/graph_outputs.jsonl | --judge-model <model>
```

Dataset: `src/rag_project/eval_dataset.json` — 85 multi-turn cases /
107 turns, including out-of-scope and adversarial turns.

[`RAG_Evaluation_Report.pdf`](RAG_Evaluation_Report.pdf) (repo root; the
UI serves a copy from `frontend/public/`) summarizes the latest run:
**107 evaluated turns, 96.2% validation accuracy, 99.2% faithfulness**
(mean latency 19.4 s). The report itself notes that its contextual
relevancy figure is a manually overridden reported value rather than a
recomputed metric. If you regenerate the report, re-copy the PDF into
`frontend/public/` so the sidebar link stays current.

## Corpus artifacts (fresh clones)

- `src/rag_project/corpus.jsonl` — **tracked** slim corpus (2,366 chunks:
  text + source/title/pages/citation, no images), used for BM25 and for
  hydrating Pinecone hits. Fresh clones get it via git.
- Dense vectors live in **Pinecone** (external service). Populate/rebuild
  the index with `uv run python scripts/build_corpus.py` (needs the legacy
  chunk pickle — see below — plus `OPENROUTER_API_KEY` and `PINECONE_*` in
  `.env`; it creates the index if missing, embeds in batches with
  rate-limit backoff, and prints `PINECONE_INDEX_HOST` to configure).
- `src/rag_project/final_arxiv_pdfs/` (source papers, gitignored) and
  `data/app.db` (saved chats; recreated automatically on backend startup)
  are local-only.

The notebooks in `src/rag_project/` document the legacy pipeline that
produced the chunk pickle: `fix.ipynb` downloads the arXiv papers and
backfills chunk source/title/page/citation metadata, and
`ingestion.ipynb` built the old Chroma index (install their dependencies
with `uv sync --extra tools`). Secrets (`.env*`) are covered by
`.gitignore` — see `.env.example` for the template.

## CLI

The original terminal chatbot is still available:

```bash
uv run rag-project
```

## Project layout

```
src/rag_project/
  agent.py                  LangGraph agent (async nodes, streaming generation)
  retrieval.py              Multi-query hybrid retrieval + rerank (lazy init)
  config.py                 Environment-driven settings (no hardcoded paths)
  api/                      FastAPI app: routers, Clerk auth, schemas
  db/                       SQLAlchemy models for saved chats (SQLite default)
  services/                 Chat streaming orchestration + rate limiting
  evaluation_pipeline.py    DeepEval evaluation harness
  eval_dataset.json         85 evaluation cases / 107 turns
  corpus.jsonl              Slim runtime corpus (texts + citations, tracked)
  ingestion.ipynb           Legacy: Chroma indexing (superseded by scripts/)
  fix.ipynb                 Paper download + source/citation backfill
scripts/
  build_corpus.py           corpus.jsonl + Pinecone index builder
frontend/
  app/                      Routes: chat home, /sign-in, /sign-up
  components/chat/          Shell, sidebar, header, message list, composer
  components/ui/            shadcn/ui primitives
  hooks/                    use-chat (guest/saved flows), use-chats
  lib/api/                  REST client + SSE parser + shared types
  public/RAG_Evaluation_Report.pdf
RAG_Evaluation_Report.pdf   Evaluation summary (served copy: frontend/public/)
```

## Notes & limitations

- Guest transcripts live only in browser memory; claiming works through
  the email modal flow. Social-OAuth redirects reload the page, so a
  guest transcript can't be claimed that way (MVP limitation).
- The name shown by Clerk's hosted sign-in/sign-up widgets is set in the
  Clerk dashboard — rename it there to “Know LLMs” to match the UI.
- SQLite + in-memory rate limiting suit a single backend instance;
  point `DATABASE_URL` at a client-server database (and install its
  driver) before scaling out.
- Chat/embedding models default to free OpenRouter models and are
  subject to their availability and rate limits.
