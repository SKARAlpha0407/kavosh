# Kavosh

**Live: https://kavosh-app.vercel.app**

*Kavosh (کاوش) is Persian for "exploration".*

Kavosh finds, ranks, summarises and maps arXiv papers on a research topic. You
type a topic; it pulls candidate papers from arXiv, ranks them by meaning with a
sentence-embedding model, writes a TL;DR / problem / method / benchmarks summary
for each with an LLM (and checks that summary against the abstract), writes a
cross-paper synthesis, and draws a 3D reading map of how the papers relate.

It grew out of an earlier study of how word embeddings cope with noisy text, and
asks the same question about search: see [docs/NOISE_STUDY.md](docs/NOISE_STUDY.md)
and the results below. Full write-up: [REPORT.md](REPORT.md).

**Stack:** FastAPI · MiniLM embeddings (sentence-transformers locally, ONNX Runtime
when hosted) · PostgreSQL + pgvector · Groq (`openai/gpt-oss-20b`) · Next.js 16
(pages router) · Tailwind v4 · react-force-graph-3d.

| Part | Runs on |
|---|---|
| Website | Vercel |
| API | Railway, 512 MB, Amsterdam |
| Database | Supabase, Ireland |

A new search takes about 11 to 14 seconds and an exact repeat under a second
(two new topics timed on 28 December 2026).

## Quick start (Docker)

    GROQ_API_KEY=<your key> docker compose up --build     # Postgres+pgvector and API on :8000
    cd frontend && npm install && npm run dev             # UI on :3000

## Manual setup

Prerequisites: Python 3.12, PostgreSQL 16 with pgvector, Node.js 20+, a Groq API
key (https://console.groq.com/keys).

1. `pip install -r backend/requirements.txt`
2. Copy `.env.example` to `backend/.env` and set `GROQ_API_KEY` and
   `DATABASE_URL` (the built-in default points at the original developer's
   local user, so set your own).
3. `createdb research && psql research -c "CREATE EXTENSION IF NOT EXISTS vector;"`
4. `cd backend && alembic upgrade head && cd ..`
5. `./dev.sh` (backend on :8000 with auto-reload, frontend on :3000)

Open http://localhost:3000. API docs are at http://localhost:8000/docs (served
to this machine only; tunnel visitors get 404 unless `EXPOSE_DOCS=1`).

## Database on Supabase

Supabase can host the database (Postgres + pgvector). It cannot run the API:
its functions are TypeScript with 256 MB of memory, and the API is Python with
an embedding model. The API is hosted separately (see "Hosting the API").

1. In the Supabase project, open **Connect**, choose **Session pooler**, and copy
   the string into `DATABASE_URL` in `backend/.env` with your database password.
   (The direct connection needs IPv6, and the transaction pooler is not for this.)
2. `python backend/scripts/migrate_to_supabase.py --check` connects and changes nothing.
3. `python backend/scripts/migrate_to_supabase.py` creates the tables, copies the
   local `research` database, and commits only if every row matches.

Row level security is on with no policies, so the project's public API key cannot
read the tables. Supabase pauses free projects after about a week of low activity;
resume one from its dashboard. To go back, point `DATABASE_URL` at the local database.

## Hosting the API

`backend/Dockerfile.server` is a small version of the API for a 512 MB server
(peak 396 MB with three new searches at once). It runs the same MiniLM model
through ONNX Runtime instead of PyTorch, so its vectors match the stored ones.
It runs on Railway at https://kavosh-api.up.railway.app. Railway no
longer reads config files for new services, so its settings live in its dashboard:
region EU West (next to the database), health check path `/health`, serverless on,
and these variables:

| Variable | Value |
|---|---|
| `RAILWAY_DOCKERFILE_PATH` | `backend/Dockerfile.server` |
| `DATABASE_URL` | the same Session pooler string as in `backend/.env` |
| `GROQ_API_KEY` | your Groq key |
| `CLIENT_IP_HEADER` | `x-real-ip`, so the rate limit counts each visitor separately |

Database migrations are not run on deploy: after adding one, run
`cd backend && alembic upgrade head` with `DATABASE_URL` pointing at Supabase.

The website finds the API through `frontend/.env.production`. The API sleeps when
idle and takes a few seconds to wake.

## Using the deployed site

https://kavosh-app.vercel.app works on any device; its searches run on the hosted
API above. To try the site with the backend on your laptop instead:

```bash
./dev.sh        # terminal 1: backend on localhost:8000
./tunnel.sh     # terminal 2: prints a link like
                # https://kavosh-app.vercel.app/?api=https://<name>.trycloudflare.com
```

Open or share that link. Each device remembers the backend address for 24
hours, so later visits work without `?api=`; the address is forgotten when it
stops answering, and the status bar has a reset control. The tunnel URL changes
every time `./tunnel.sh` starts, and that link works only while both commands run.

**Before a demo:** search each topic you plan to show once in advance. Papers,
embeddings and summaries are then stored, and an exact repeat within 6 hours returns
the saved answer with no arXiv or LLM calls.

## Features

- **Semantic ranking** with a swappable embedder (`EMBED_MODEL`, default
  `all-MiniLM-L6-v2` on CPU). Scores are a sigmoid-calibrated cosine with a
  boost for titles containing the query; exact-title matches are pinned first.
- **Hybrid retrieval** (on by default; `HYBRID_RETRIEVAL=0` for dense only):
  hand-written BM25 and the dense ranking are fused by Reciprocal Rank Fusion.
  Results are shown in that fused order, with the fused score
  (`DISPLAY_ORDER=score` re-sorts them by the dense score instead).
- **Saved answers:** an exact repeat of a topic within 6 hours returns the whole
  stored answer. Only complete answers are saved, so a failure is never frozen.
- **Persistent cache** in Postgres + pgvector (cosine; HNSW index): papers,
  embeddings and LLM summaries are stored. Short topics (two words or fewer)
  searched within 12 hours can skip arXiv; stored summaries are reused for any
  paper seen before. Failed summaries are never stored.
- **LLM summaries** (Groq) requested 8 papers per call with defensive JSON
  parsing, and a **grounding check** reporting how many summary terms appear in
  the abstract.
- **arXiv politeness:** requests are paced (3 s apart, 20 s timeout), results
  are cached per topic for 6 hours, a 429 pauses arXiv calls for 60 s, and the
  closest stored papers are shown (marked "Stored copy") when arXiv is down.
  Searches are limited to 10 per visitor and 30 in total per minute.
- **Explainability:** each result lists the query terms it matched, highlighted
  in its title.
- **Reading map:** 3D graph of up to 30 papers. Links combine abstract
  similarity, shared categories and shared authors; clusters come from greedy
  modularity and are named by the LLM. Colour = publication year (one-hue ramp), size = number of links.
  Hover a paper for its arXiv page and PDF; click to see its closest papers.
- **Observability:** `GET /metrics` (latency per stage and cache path, cache
  hit rates, LLM calls saved; this machine only) and `GET /health` (active
  models and database status).
- **Interface:** start page with live backend status, three-pane results
  (ranked list, reader with synthesis / paper tabs, map), light and dark
  themes, reduced-motion support.

## Results: search under noisy queries

816 arXiv papers from six categories; each paper's title is the query and its
abstract the relevant document; 5 noise seeds. nDCG@10:

| System | Clean | 50% typos | 50% words dropped | 50% unfamiliar words |
|---|---|---|---|---|
| MiniLM (the app's encoder) | 0.950 | 0.777 | 0.698 | 0.524 |
| **MiniLM + BM25 (the app)** | **0.978** | **0.891** | **0.815** | **0.742** |
| e5-small + BM25 | 0.988 | 0.921 | 0.844 | 0.802 |
| BM25 alone | 0.983 | 0.900 | 0.843 | 0.843 |

- Dense encoders lose the most when query words are unfamiliar. Fusing MiniLM with
  BM25 cuts that loss from 0.43 to 0.24.
- **BM25 alone still beats the app's hybrid on this test.** A title shares most of its
  words with its own abstract, which favours exact matching.
- On two-word topics over all 816 papers, the hybrid put the right paper in the top
  five 75% of the time, against 55% for MiniLM alone.

All ten systems, the paired tests and the caveats are in
[REPORT.md §8](REPORT.md#8-evaluation-and-results).

Reproduce:

    python -m eval.build_dataset --per-category 150       # corpus from arXiv (~1 min)
    python -m eval.run_benchmark --models all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5 \
        hash-ngram bm25 hybrid:all-MiniLM-L6-v2           # noise robustness, 5 seeds
    python -m eval.calibrate_thresholds                   # data-driven cache thresholds
    python -m eval.embedding_map                          # t-SNE + silhouette

Outputs land in `eval/results/` (`summary.md`, CSV, JSON, plots). The ten-system
results in the table are in `eval/results/embedding_study/`.

## Tests

    python -m pytest tests -q        # offline tests: no network, database or API key needed
    python qa/regression_v2.py       # live API regression (server must be running)
