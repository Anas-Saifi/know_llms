# Know LLMs — Frontend

Next.js (App Router) + Tailwind v4 + shadcn/ui chat interface for the
FastAPI backend in the repository root. Anonymous users can chat
immediately; signing up with Clerk saves their chat history.

## Setup

```bash
npm install
cp .env.example .env.local   # set NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY (+ API URL if needed)
npm run dev                  # http://localhost:3000
```

The backend must be running separately (`uv run rag-api` from the repo
root, port 8000) with matching Clerk settings in the root `.env`
(`CLERK_ISSUER` / `CLERK_JWKS_URL`). In the Clerk dashboard, allow
redirect origin `http://localhost:3000`.

## Behavior

- **Guest:** `POST /api/v1/guest/chat/stream` — transcript kept in memory
  only; reload starts fresh.
- **Sign up to save:** after the first guest answer, a banner offers Clerk
  modal sign-up. On success the current transcript is imported via
  `POST /api/v1/chats/import` and becomes a saved chat.
- **Signed in:** chats list in the sidebar (grouped by date, searchable,
  deletable); streaming via `/api/v1/chats/{id}/messages/stream` with the
  Clerk session token attached. Sign-out clears the screen; history
  returns on next sign-in.
- **Streaming:** SSE events `status` → `citations` → `token` → `done` /
  `error` are parsed in `lib/api/sse.ts` and consumed by `hooks/use-chat.ts`.
- **Evaluation report:** the sidebar shows an "Evaluation Report" card
  above the user card linking to `public/RAG_Evaluation_Report.pdf`
  (served copy of the repo-root report; re-copy when regenerated).

## Key files

- `components/chat/chat-shell.tsx` — layout: sidebar + header + messages + composer
- `hooks/use-chat.ts` — send/stop/open/delete/claim logic for both flows
- `hooks/use-chats.ts` — saved-chat list query
- `lib/api/client.ts` — typed REST + streaming calls (Bearer auth)
- `components/providers.tsx` — Clerk + theme + React Query + toaster providers

## Scripts

```bash
npm run dev     # development server
npm run build   # production build
npm run lint    # ESLint
```
