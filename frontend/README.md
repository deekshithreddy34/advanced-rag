# Advanced RAG Studio — frontend

React + TypeScript + Vite, Tailwind CSS 4, React Router, TanStack Query, Axios, Zustand and Lucide.

## Run locally (PowerShell)

Place this `frontend` directory beside your existing `backend` directory. Start PostgreSQL and the FastAPI backend as usual (`uvicorn app.main:app --reload`). Then in another terminal:

```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run dev
```

Open http://localhost:5173. Use Node 22 LTS or another version compatible with the dependencies. `npm run build` performs a TypeScript check and creates `dist/`.

## Features

- Knowledge bases: list, create, edit and select.
- Documents: PDF upload, fixed/recursive processing, PageIndex tree build/view/rebuild/delete.
- Adaptive chat: automatic and manual routing, citations, evidence, diagnostics, fallback controls.
- Conversations: persistent history using the previously planned conversation endpoints.
- Retrieval lab: semantic, BM25, hybrid, rerank, HyDE, advanced, multi-hop, PageIndex, routing preview; ranked evidence and expandable tree with selected nodes.
- Evaluation: JSON dataset creation, run configuration, historical results, metric bars, individual evidence and judge diagnostics.
- Performance: process-local cache and database-pool stats.

## Integration notes

API contracts follow the Phase 28 backend examples, not a live OpenAPI schema. All URL construction lives in `src/api.ts`, except specialist retrieval calls in `src/pages/Lab.tsx`. Verify the conversation request/response shape against `/docs`, particularly the history rewriting field and message-list response. Adaptive chat is deliberately stateless; its local session is not persisted. The conversation view uses the separate persistent hybrid conversation pipeline. No fake data or mocked results are shown. Errors are displayed from FastAPI. Citation evidence is rendered as plain text (not HTML); source panels are expandable.

The backend currently uses development identity and lacks production authentication. This frontend does not implement a pretend login; real authentication and authorization must be added with Phase 34 backend support. Keep the server local. Never put an OpenRouter key in Vite environment variables. Dataset IDs, document IDs and actual content must come from your backend. Some benchmark and indexing requests are synchronous and may take substantial time; the UI disables repeat submissions while they run. Do not reload while waiting if you need the response. No cancellation of backend jobs is implied.

No document delete API was implemented in the preceding backend phases, so the interface does not expose it. Benchmark reports use the existing result endpoint (first 100 records, sufficient for the current 20-operation cap). If deploying a static build, configure SPA history fallback and FastAPI CORS for the real origin.

## Verification

Install packages and run `npm run build`, then smoke-test each screen against your actual backend. The frontend was generated from conversation API contracts; live backend integration has not been verified.
