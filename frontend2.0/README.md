# RAG Studio — frontend v2

A React + TypeScript workspace for the existing Advanced RAG FastAPI backend. The redesigned interface uses a charcoal navigation rail, warm neutral surfaces, violet primary actions, teal evidence states, amber document states, and rose evaluation accents. The light/dark preference is saved locally.

## Run locally (Windows PowerShell)

Replace your previous `frontend` folder with this one (keep a backup of your local changes). Place it next to `backend` in your existing project. Start the backend as usual, then run:

```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run dev
```

Open http://localhost:5173. Use a compatible Node.js version such as Node 22 LTS. Run `npm run build` to check types and build the app. `npm run format` applies the included Prettier configuration to future edits; `npm run format:check` checks formatting. No OpenRouter key belongs in the frontend.

## Screens

- Overview: actual knowledge base count, indexed documents, stored chunks, recent files, and available benchmark runs (the backend lists at most 100 runs). Unknown values display a dash.
- Knowledge bases: list, create, edit, select.
- Documents: PDF upload, fixed/recursive processing, PageIndex build/view/rebuild/delete.
- Adaptive chat: automatic/manual routing, suggested prompts, citation links that open evidence, diagnostics, fallback controls.
- Conversations: persisted conversation history and follow-up questions.
- Retrieval lab: semantic, BM25, hybrid, rerank, HyDE, advanced, multi-hop, PageIndex and route preview.
- Evaluation: JSON dataset creation, benchmark execution, historical results, metric comparisons and per-question evidence.
- Performance: cache hit rates and numeric connection-pool metrics with expandable raw diagnostics.

## Integration notes

API contracts follow the backend code from the previous development phases. The persistent conversation POST endpoint has been corrected to `/conversations/{conversation_id}/chat` and the history option to `use_conversation_history`. Adaptive chat remains stateless. No fabricated statistics or chat responses are supplied. Some indexing and benchmark operations are synchronous; the UI does not imply server-side cancellation.

Authentication remains unimplemented in the existing backend. Keep the server local until authorization is added. The API reference link targets the default local FastAPI server. A deployment needs CORS configuration and SPA history fallback. There is no document delete endpoint in the current backend.

## Verification

Source syntax and archive integrity were checked. Dependency installation and a full Vite build were not available in the generation environment; run `npm install` and `npm run build` locally, then smoke-test each screen against your actual backend. The redesign has not been visually verified in a live browser. No backend files are modified by this package.
