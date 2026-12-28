# Kavosh: project report

*Kavosh (کاوش) is Persian for "exploration". Live at https://kavosh-app.vercel.app. Last updated
28 December 2026.*

## 1. Overview

Kavosh helps students and researchers get into a topic quickly. Given a topic,
it retrieves candidate papers from arXiv, ranks them by meaning with a sentence
embedding model, summarises each one with an LLM (TL;DR, problem, method,
benchmarks) and checks the summary against the abstract, writes a cross-paper
synthesis, and draws a 3D reading map of how the papers relate.

| Layer | Technology |
|---|---|
| Backend | FastAPI (Python 3.12 or newer) |
| Embeddings | `all-MiniLM-L6-v2` on CPU: sentence-transformers locally (swappable), ONNX Runtime on the hosted API |
| LLM | Groq API, `openai/gpt-oss-20b` |
| Storage | PostgreSQL + pgvector (HNSW cosine index), SQLAlchemy 2, Alembic; Supabase (PostgreSQL 17) in production |
| Frontend | Next.js 16 (pages router), React, Tailwind CSS v4, react-force-graph-3d / three.js |
| Evaluation | `eval/` harness (noise benchmark with paired tests, short queries, clustering, threshold calibration, running cost, t-SNE) |
| Deployment | Website on Vercel, API on Railway, database on Supabase (Section 10); `docker-compose.yml` for a one-command local backend |

The project follows an earlier study of word embeddings under textual noise and
asks the same question about search (Section 8 and `docs/NOISE_STUDY.md`).

## 2. Architecture

```mermaid
flowchart LR
    U([User])
    subgraph FE["Frontend · Next.js"]
        IDX["pages/index.tsx<br/>start page, results, reader"]
        RM["components/ReadingMap.tsx<br/>3D graph, colour = year"]
        MO["components/Motion.tsx<br/>reveal, meters, pixels"]
        API["lib/api.ts<br/>types, backend address"]
    end
    subgraph BE["Backend · FastAPI :8000"]
        MAIN["app/main.py<br/>/search /health /metrics"]
        ARX["app/arxiv_client.py<br/>all: + ti: search, tier sort"]
        EMB["app/embedders.py + embedding_service.py"]
        HYB["app/hybrid.py<br/>BM25, RRF, matched terms"]
        LLM["app/llm_service.py<br/>summaries, synthesis, cluster names"]
        GRD["app/grounding.py"]
        TEL["app/telemetry.py"]
        CACHE["app/db + pipeline_cache.py"]
    end
    subgraph DB["PostgreSQL + pgvector"]
        PAPERS[("papers")]
        EMBEDS[("paper_embeddings<br/>vector(384), HNSW")]
        INSIGHTS[("paper_insights")]
    end
    ARXAPI[["arXiv API"]]
    GROQ[["Groq API"]]

    U --> IDX
    IDX --> API -->|POST /search| MAIN
    IDX --> RM
    MAIN --> EMB
    MAIN --> HYB
    MAIN --> GRD
    MAIN --> TEL
    MAIN <--> CACHE
    CACHE <--> PAPERS
    CACHE <--> EMBEDS
    CACHE <--> INSIGHTS
    MAIN --> ARX --> ARXAPI
    MAIN --> LLM --> GROQ
```

The backend is organised as small modules (arXiv client, embedders, hybrid
retrieval, LLM service, grounding, telemetry, database layer) orchestrated by
the `search()` handler in `main.py`. All tunable values live in `config.py` and
are read from the environment.

## 3. Search pipeline

`POST /search` with `{topic, max_results}` (default 5) first looks for a **saved
answer**: the same topic (case and spacing ignored) searched within 6 hours under the
same settings returns the stored response with no arXiv or LLM calls. Only complete
answers are saved, so a failed summary is never frozen. Otherwise it runs these steps:

1. **Embed the topic** with the active embedder.
2. **Cache-first lookup.** Query `paper_embeddings` by cosine similarity with a
   12-hour freshness window (Postgres chooses an exact scan or the HNSW index;
   the HNSW scan is told to keep searching until the filter yields enough rows). For short topics (≤ 2 words), if the best
   hit reaches `CACHE_TOP_SCORE` and at least `max_results` hits reach
   `CACHE_STRONG_SCORE`, the stored papers are used and arXiv is skipped.
3. **Otherwise fetch from arXiv** (`arxiv_client.search_papers`): up to 50
   candidates from an `all:` query; a `ti:` title query for up to 10 more runs
   only when fewer than 3 of those titles contain every significant query word.
   Versions of one paper are merged (newest kept) and the list is tier-sorted
   (exact title first, then titles containing every significant word). User
   text is escaped so it cannot change the query. Requests are paced, cached
   per topic and backed off after a 429; if arXiv is unavailable, the closest
   stored papers are returned (`cache_path: "stale"`) or the API answers 503.
4. **Rank** by cosine similarity, reusing stored vectors and embedding only new
   abstracts. With `HYBRID_RETRIEVAL=1` (the default), BM25 over title +
   abstract is fused with the dense ranking by Reciprocal Rank Fusion
   (`k = 60`).
5. **Order and score for display.** Results keep the fused order and show the fused
   score scaled to 0..1 (1.0 = first in both rankings); a near-exact title match is
   pinned to 1.0. This beat re-sorting by the dense score (Section 8.4).
   `DISPLAY_ORDER=score` restores the older behaviour: a rescaled cosine,
   `sigmoid(10 · (cosine − β))`, with a `TITLE_BOOST` when the topic is in the title.
6. **Summaries.** Stored summaries are read first; missing ones are requested
   from Groq 8 papers per call and parsed defensively (`_safe_json_loads` keeps
   valid escapes and repairs raw LaTeX; items are aligned by position, or by
   declared index only when unambiguous). Summaries with no content ("Error" or
   all "N/A") are never stored, and stored ones are treated as missing.
7. **Grounding check** (`grounding.py`): the share of summary terms found in
   the abstract, and the terms that were not (no score when there is nothing
   to check).
8. **Synthesis**: one Groq call combining the summaries.
9. **Reading map**: up to 30 papers. Link weight = 0.65 × abstract similarity
   + 0.25 × category overlap (Jaccard) + 0.10 × shared author; links above a
   threshold are kept. Node size is the number of links. Clusters are greedy
   modularity communities, named by one Groq call.
10. **Write-back** of papers, embeddings, summaries and the complete answer, and
    telemetry. Papers and vectors are each saved in one statement, so a new search
    costs two round trips to the database instead of about a hundred.

```mermaid
sequenceDiagram
    autonumber
    participant C as Frontend
    participant M as main.py
    participant DB as Postgres + pgvector
    participant A as arXiv API
    participant G as Groq API

    C->>M: POST /search {topic, max_results}
    M->>DB: saved answer for this topic (6 h)?
    Note over M,DB: if found, it is returned at once
    M->>M: embed topic
    M->>DB: nearest papers (12 h window)
    alt short topic and strong cache hits
        DB-->>M: stored papers
    else
        M->>A: all: query, then ti: query
        A-->>M: candidates
        M->>DB: stored vectors for candidates
        M->>M: rank (dense + BM25, fused by RRF)
        M->>DB: save papers and embeddings
    end
    M->>DB: stored summaries
    M->>G: summarise missing papers (8 per call)
    M->>DB: save new summaries
    M->>G: synthesis
    M->>M: graph links and clusters
    M->>G: cluster names
    M->>DB: save the complete answer
    M-->>C: papers, synthesis, graph, meta
```

## 4. API

| Endpoint | Purpose |
|---|---|
| `POST /search` | Run the pipeline. Body: `topic` (1–500 chars, not blank), `max_results` (integer 1–50, default 5). Errors: 404 no papers, 422 invalid body, 429 rate limit, 503 arXiv unavailable (429/503 carry `Retry-After`). |
| `GET /health` (also `HEAD`) | Status, database status, the active embedding model, LLM and hybrid setting. |
| `GET /metrics` | Uptime, counters, cache hit rates, and p50/p95/mean latency per pipeline stage and cache path. Hidden from remote visitors. |
| `GET /docs` | Interactive API documentation generated by FastAPI. Hidden from remote visitors unless `EXPOSE_DOCS=1`. |

Response of `/search`:

| Field | Contents |
|---|---|
| `papers[]` | `title`, `abstract`, `authors`, `arxiv_id`, `arxiv_url`, `pdf_url`, `published`, `categories`, `relevance_score`, `summary` (`tldr`, `problem`, `methods`, `benchmarks`, `grounding`), `matched_terms` |
| `synthesis` | Cross-paper synthesis text |
| `graph.nodes[]` | `id`, `title`, `val`, `cluster`, `year`, `short_label` (e.g. "Ye 2024"), `primary_category`, `degree`, `author_surnames`, `arxiv_url`, `pdf_url` |
| `graph.links[]` | `source`, `target`, `weight` |
| `meta` | `cache_path` (`warm` = cache-first hit, `cold` = fetched from arXiv, `stale` = arXiv unavailable, stored papers shown, `saved` = exact repeat, stored answer), `latency_seconds`, `embed_model`, `hybrid_retrieval` |

A topic with no arXiv matches returns 404 ("No papers matched ..."), which the
frontend shows as an empty result rather than an error. Other errors are shown
as plain messages; the frontend never displays raw response bodies.

## 5. Data layer

```mermaid
erDiagram
    papers ||--o{ paper_embeddings : has
    papers ||--o{ paper_insights : has
    papers {
        text arxiv_id PK
        text title
        text abstract
        text_array authors
        text_array categories
        date published
        text arxiv_url
        text pdf_url
        timestamptz fetched_at
    }
    paper_embeddings {
        text arxiv_id PK
        text model_name
        vector embedding "vector(384), HNSW cosine"
        timestamptz created_at
    }
    paper_insights {
        text arxiv_id PK
        text llm_model PK
        text tldr
        text problem
        text methods
        text benchmarks
        timestamptz created_at
    }
    search_answers {
        text topic_key PK
        int max_results PK
        text config_key PK
        jsonb response
        timestamptz created_at
    }
```

- **papers:** one row per arXiv ID, as returned by arXiv including the
  version (`2605.12335v2`, or `hep-th/9804003v2` for old-style IDs).
- **paper_embeddings:** a 384-dimensional vector per paper with an HNSW cosine
  index. The primary key is `arxiv_id` alone, so only one embedding model's
  vector is kept per paper; reads filter on `model_name` so vectors from
  different models are never mixed.
- **paper_insights:** LLM summaries keyed by `(arxiv_id, llm_model)`.
- **search_answers:** complete responses. `config_key` covers every setting that
  shapes an answer, so changing one makes old answers unusable. Expired rows are
  deleted, and at most 1,000 are kept.
- Writes are upserts (`ON CONFLICT`). Alembic creates the schema (`0001` tables,
  `0002` saved answers, `0003` row level security).
- **Privacy on Supabase:** row level security is on with no policies, so the
  project's public API key cannot read any table. The backend connects as the
  tables' owner, which bypasses it.

## 6. Frontend

- **Start page** (`pages/index.tsx`): a live status bar from `/health`, a
  headline revealed word by word, a search field with example topics, a
  "what happens when you search" section whose lines darken as they scroll
  into view, and a wordmark footer.
- **Results:** three panes on wide screens (ranked list | reader | map),
  stacking below 1024 px. Ranked rows show rank, title with matched terms
  highlighted, author · year · category, and relevance as a segmented meter.
  The reader has a Synthesis tab (with the papers it draws from) and a Paper
  tab (TL;DR, problem, method, benchmarks, summary check, abstract, arXiv and
  PDF links).
- **Loading and errors:** the request starts at once; a five-step checklist
  with a block progress bar advances on a timer alongside it (an indication,
  not live progress). Empty and error states use plain language; a search can
  be replaced by a new one and times out after 120 s. Stale answers carry a
  "Stored copy" badge. The status bar waits up to 45 s for a sleeping API.
- **Reading map** (`components/ReadingMap.tsx`): 3D force graph. Colour is
  publication year on a single-hue ramp; size is link count; ranked results
  carry a ring; selecting a paper highlights its neighbours and dims the rest.
  Hovering a node shows a card with arXiv page and PDF buttons; the details
  panel lists the most similar papers; clusters can be filtered. The layout is
  computed before the first frame, so the graph does not animate, and the
  camera is framed from the laid-out positions.
- **Design:** tokens in `styles/globals.css` (ice-blue / navy palette, light and
  dark themes; resting text is at least 4.5:1 contrast, and the pale "ghost"
  colour appears only briefly while words animate in), Geist and Geist Mono via
  `next/font`, motion primitives in `components/Motion.tsx` that respect
  `prefers-reduced-motion`. The design rules are recorded in
  `docs/DESIGN.md`.
- **Backend address** (`lib/api.ts`): a `?api=` link to a bare tunnel or local
  origin (remembered for 24 hours, dropped when it stops answering, resettable
  from the status bar), else `NEXT_PUBLIC_API_BASE` (set for production builds in
  `frontend/.env.production`), else `http://localhost:8000`.

## 7. Configuration

Environment variables (see `.env.example`; defaults in `backend/app/config.py`):

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — (required) | Groq authentication |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | LLM for summaries, synthesis, cluster names |
| `DATABASE_URL` | `research` on localhost as the original developer's user | Postgres connection; set it in `backend/.env`. On Supabase, the Session pooler string |
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | Must be 384-d for the live server (also `BAAI/bge-small-en-v1.5`, `hash-ngram:384`) |
| `EMBED_BACKEND` | — | `onnx` runs MiniLM through ONNX Runtime, without PyTorch (the hosted API) |
| `HYBRID_RETRIEVAL` | `1` | BM25 + dense fusion |
| `DISPLAY_ORDER` | `fused` | `fused` keeps the RRF order; `score` re-sorts by the dense score |
| `ANSWER_CACHE_HOURS` / `ANSWER_CACHE_MAX_ROWS` | `6` / `1000` | How long and how many complete answers are kept (`0` hours = off) |
| `ARXIV_CANDIDATES` | `50` | Candidates fetched per search |
| `ARXIV_MIN_INTERVAL` | `3` | Seconds between any two arXiv requests |
| `ARXIV_CACHE_TTL_HOURS` | `6` | How long a topic's arXiv results are reused |
| `ARXIV_COOLDOWN_SECONDS` | `60` | Pause on arXiv after an HTTP 429 |
| `SEARCH_RATE_LIMIT_PER_MIN` | `10` | Searches per visitor per minute (`0` = off) |
| `SEARCH_GLOBAL_LIMIT_PER_MIN` | `30` | Searches per minute from all visitors together (`0` = off) |
| `ARXIV_HTTP_TIMEOUT` / `ARXIV_LOCK_WAIT` | `20` / `45` | Seconds per arXiv request / longest wait for the shared arXiv slot |
| `INSIGHT_BATCH_SIZE` | `8` | Papers per LLM summary call |
| `CORS_ORIGINS` / `CORS_ORIGIN_REGEX` | localhost:3000, the live site and its previews | Allowed browser origins |
| `CLIENT_IP_HEADER` | — | Header in which the host's proxy puts the visitor's address (`x-real-ip` on Railway), used by the rate limit |
| `EXPOSE_DOCS` | `0` | Serve `/docs`, `/openapi.json` and `/metrics` to remote visitors too |
| `CACHE_TTL_HOURS` | `12` | Freshness window for the cache-first lookup |
| `CACHE_TOP_SCORE` / `CACHE_STRONG_SCORE` | `0.40` / `0.35` | Cache thresholds (measured values: 0.46 / 0.41, Section 8; not the shipped defaults) |
| `CALIB_BETA_SHORT` / `CALIB_BETA_LONG` | `0.30` / `0.35` | Display rescaling offsets (measured: 0.19 / 0.40; not the shipped defaults) |
| `TITLE_BOOST` | `0.15` | Score boost when the topic appears in the title |
| `GRAPH_MAX_NODES` | `30` | Papers in the reading map |
| `GRAPH_CLUSTERING` | `modularity` | `components` restores connected components |
| `NEXT_PUBLIC_API_BASE` (frontend) | `http://localhost:8000` | Backend address for a deployed frontend |

## 8. Evaluation and results

### 8.1 The question

An earlier study compared word embeddings for sentiment classification under
textual noise. The encoder best on clean text (BERT) degraded most under heavy
out-of-vocabulary noise, where a subword model (FastText) held up. Kavosh deploys a
BERT-family encoder on short, noisy search queries, so the research question is:

> Does the clean-accuracy versus robustness trade-off measured for
> sentiment classification also hold for retrieval, and does hybrid retrieval
> remove it?

The noise types and intensities of that study are reused unchanged
(`eval/noise.py`): character noise, word dropout and out-of-vocabulary (OOV)
injection at 5–50%.

### 8.2 Method

- **Corpus** (`eval/build_dataset.py`): 816 recent arXiv papers from cs.CL,
  cs.LG, cs.CV, cs.IR, cs.RO and stat.ML.
- **Task:** known-item retrieval. Each paper's title is the query and its
  abstract is the only relevant document, so no manual labelling is needed.
- **Metrics** (`eval/ir_metrics.py`): Recall@1, Recall@10, MRR and nDCG@10, with 95%
  Student-t intervals over 5 noise seeds. The intervals reflect noise variation
  only, not query sampling. Systems are compared query by query with paired
  Wilcoxon tests (`eval/benchmark_stats.py`).
- **Systems** (`eval/systems.py`): four 384-dimensional encoders (MiniLM, bge-small,
  e5-small, gte-small), each alone and fused with BM25 by RRF; BM25; and a character
  n-gram TF-IDF baseline. An earlier run with a hashed n-gram embedder is kept in
  `eval/results/summary.md`.

### 8.3 Results

nDCG@10. Full tables, intervals and plots: `eval/results/embedding_study/benchmark/`.

| System | Clean | 50% typos | 50% dropped | 50% OOV |
|---|---|---|---|---|
| MiniLM | 0.950 | 0.777 | 0.698 | 0.524 |
| bge-small | 0.970 | 0.851 | 0.741 | 0.634 |
| e5-small | 0.979 | 0.867 | 0.780 | 0.652 |
| gte-small | 0.979 | 0.878 | 0.776 | 0.676 |
| BM25 | 0.983 | 0.900 | 0.843 | 0.843 |
| char TF-IDF | 0.981 | 0.963 | 0.829 | 0.826 |
| **MiniLM + BM25 (the app)** | 0.978 | 0.891 | 0.815 | 0.742 |
| bge-small + BM25 | 0.982 | 0.916 | 0.828 | 0.795 |
| e5-small + BM25 | 0.988 | 0.921 | 0.844 | 0.802 |
| gte-small + BM25 | 0.986 | 0.925 | 0.845 | 0.811 |

**Answer to the research question.**

1. **The weakness carries over.** All four dense encoders lose most under OOV noise:
   31% to 45% of their clean score at the 50% level, against 14% for BM25. The newer
   encoders lose less than MiniLM under every noise type.
2. **Matching parts of words resists typos.** Character TF-IDF loses only 2% at 50%
   typos, against 9% for BM25 and 10% to 18% for the encoders.
3. **Fusion helps every encoder but does not remove the weakness.** It cuts MiniLM's
   OOV loss from 0.426 to 0.237. All four hybrids still trail BM25 at 50% OOV.
4. **BM25 is hard to beat here.** On clean queries no hybrid differs significantly
   from it. Under 50% typos the bge, e5 and gte hybrids do beat it. The app's own
   MiniLM hybrid never does.

This task favours exact matching, because a title shares most of its words with its
own abstract. BM25 also ignores injected tokens, so OOV noise acts on it like word
dropout.

### 8.4 Experiments behind the app's settings

- **Short topics** (`eval/short_queries.py`, all 816 papers as the pool): on two-word
  queries, MiniLM + BM25 put the right paper in the top five 75% of the time, against
  55% for MiniLM alone. The words come from the papers' own titles, so this does not
  test paraphrased queries.
- **Display order:** keeping the fused order beat re-sorting by the dense score for
  all four encoders when both query styles are pooled (MRR@5 +0.049 for MiniLM,
  p = 1e-12). On two-word queries alone the difference is not significant for
  MiniLM, bge and gte, and e5 is slightly better re-sorted.
- **Clustering** (`eval/clustering_real.py`, 20 real topics): modularity cut the
  largest cluster from about 82% of the map to 36% for MiniLM. Agreement with arXiv
  categories rose for every encoder, significantly for e5 and gte but not for
  MiniLM (p = 0.13) or bge (p = 0.083).
- **Cache thresholds** (`eval/calibrate_thresholds.py`): chosen on half of the
  two-word queries and reported on the other half, with each query's own paper
  excluded. For MiniLM, 0.46 / 0.41 serve 7% of short queries from stored papers with
  69% of hits on-topic. The shipped 0.40 / 0.35 serve 24% with 60% on-topic (base rate
  35%). Thresholds do not transfer: with the other encoders the shipped values would
  serve every short query, with under half the hits on-topic.
- **Grounding check** (`eval/grounding_eval.py`): it found 99.7% of terms planted in
  otherwise faithful summaries. It also flags at least one term in every one of the
  159 stored summaries tested. Its precision on real summaries is **not measured**: 100
  flags are ready for hand labelling and none are labelled yet.
- **Running cost** (`eval/latency.py`, Apple M2): MiniLM encodes the corpus about 3.5
  times faster than the other encoders (12 s against 41 to 43 s), which is why it
  stays the default although they rank better.
- **Embedding map** (`eval/embedding_map.py`): category silhouette is low for every
  encoder (0.046 for MiniLM), because cs.LG and stat.ML overlap heavily.

### 8.5 Related work and design justification

**Lexical and dense retrieval.** BM25 [2] scores documents by exact term
overlap, weighted by term rarity and document length. It is cheap and a strong
zero-shot baseline: the BEIR benchmark describes it as "a robust baseline" and
reports that dense and sparse neural retrievers often generalise worse than
other approaches [3]. Dense encoders such as MiniLM match by meaning, so they
can find a paper that never uses the query's words, but a rare term is only one
of many tokens averaged into a single vector.

**Hybrid retrieval.** Blended RAG [4] combines semantic and keyword queries and
reports NDCG@10 of 0.87 on TREC-COVID against 0.804 for COCO-DR Large (+8.2%),
and 0.67 on Natural Questions against 0.633 for monoT5-3B (+5.8%). These are
the authors' own results on their setup, not a guarantee for other corpora.

**Rank fusion.** BM25 scores are unbounded while cosine similarity lies in
[−1, 1], so a weighted sum of raw scores needs normalisation to be meaningful.
Reciprocal Rank Fusion (RRF) [1] uses only rank positions, so no normalisation
is needed. It scores a document by the sum of 1 / (k + rank) over the rankings
being fused. Cormack et al. fixed k = 60 in a pilot and found it near-optimal
on their TREC experiments; that setting was tuned for those collections, not
for a pool of about 50 candidates like ours.

**What this project measures.** Kavosh fuses BM25 and MiniLM with RRF (`k = 60`) and
shows results in that order, which is what the benchmark's hybrid system measures. The
benchmark supports the fusion over MiniLM alone in every condition. It does not show an
advantage over BM25 alone, for the reason given in 8.3. Two things are untested: queries
that share no words with the right paper, where dense retrieval should matter most, and
other values of `k`.

**References**

1. G. V. Cormack, C. L. A. Clarke and S. Büttcher, "Reciprocal rank fusion
   outperforms Condorcet and individual rank learning methods," in *Proc. 32nd
   Int. ACM SIGIR Conf. Research and Development in Information Retrieval*,
   2009, pp. 758–759, doi: 10.1145/1571941.1572114.
2. S. Robertson and H. Zaragoza, "The probabilistic relevance framework: BM25
   and beyond," *Foundations and Trends in Information Retrieval*, 2009,
   doi: 10.1561/1500000019.
3. N. Thakur, N. Reimers, A. Rücklé, A. Srivastava and I. Gurevych, "BEIR: A
   heterogeneous benchmark for zero-shot evaluation of information retrieval
   models," in *Proc. NeurIPS Datasets and Benchmarks Track*, 2021,
   arXiv:2104.08663.
4. K. Sawarkar, A. Mangal and S. R. Solanki, "Blended RAG: Improving RAG
   (retriever-augmented generation) accuracy with semantic search and hybrid
   query-based retrievers," in *Proc. IEEE 7th Int. Conf. Multimedia Information
   Processing and Retrieval (MIPR)*, 2024, arXiv:2404.07220.

## 9. Testing

- **`tests/`** (82 pytest tests; no network, database or API key needed; arXiv, Groq
  and Postgres are stubbed):
  - `test_api.py`: the real `/search` pipeline end to end (title pin,
    grounding, graph, scores sorted), the hybrid flag, `/metrics` and
    `/health`, arXiv query escaping, private pages, strict input types, CORS,
    and the documented error responses.
  - `test_arxiv_resilience.py`: arXiv pacing, cooldown after 429, the topic
    cache (keys and copies), title-query skipping, version merging, old-style
    IDs, timeouts, the per-visitor and global rate limits, and 503/429
    responses.
  - `test_db_connection.py`: connection strings as Supabase gives them, TLS, and
    the pooler setting.
  - `test_hosting.py`: visitor addresses behind the host's proxy, and the ONNX
    backend refusing a model it cannot reproduce.
  - `test_llm_output.py`: JSON repair (LaTeX and real escapes), alignment of
    summaries to papers, chunked summary calls, truncated replies, synthesis
    fallbacks.
  - `test_insight_cache.py`: failed summaries are not stored and get no
    grounding score.
  - `test_retrieval.py`: embedders, registry caching, BM25, RRF, matched terms,
    grounding, and the benchmark end to end on a toy corpus.
  - `test_ir_metrics.py`, `test_noise.py`: metrics, intervals, and the noise
    functions.
- **`qa/regression_v2.py`:** live regression against a running server:
  validation, CORS, functional invariants on the graph, and concurrent load.
- **Frontend:** `npx tsc --noEmit` and `npm run build`.

## 10. Running and deployment

- **Local:** `./dev.sh` starts the backend (uvicorn with auto-reload on
  127.0.0.1:8000) and the frontend (Next.js dev server on :3000). See README
  for setup. `/docs` and `/metrics` answer only requests made on this machine.
- **Database cleanup:** `backend/scripts/cleanup_2026_11.sql` re-keys
  old-style arXiv IDs, removes older paper versions and removes summaries with
  no content. Take a `pg_dump` backup first.
- **Docker:** `docker-compose.yml` starts Postgres + pgvector and the API
  (published on 127.0.0.1:8000 only); the backend image installs CPU-only
  PyTorch and runs `alembic upgrade head` on start.
- **Production:**

  | Part | Host | Notes |
  |---|---|---|
  | Website | Vercel, https://kavosh-app.vercel.app | Deployed from `main` |
  | API | Railway, Amsterdam, https://kavosh-api.up.railway.app | `backend/Dockerfile.server`; sleeps when idle |
  | Database | Supabase, Ireland | PostgreSQL 17, pgvector 0.8.2, Session pooler |

- **Fitting the API into 512 MB.** With PyTorch the server used 556 MB once the model was
  loaded. The hosted image runs the same MiniLM weights through ONNX Runtime. On 300
  stored abstracts its vectors matched the stored ones (cosine 1.000000), so nothing had
  to be re-embedded. In a container limited to 512 MB and 1 CPU, memory peaked at 396 MB
  with three new searches at once. A quantised model used about 40 MB less but its
  vectors differed (mean cosine 0.989), so it was not used.
- **Moving the database.** `backend/scripts/migrate_to_supabase.py` copied 1,910 papers
  and vectors, 250 summaries and 4 answers in one transaction, committed only after every
  row matched. Exact scans then scored the same pairs within 2e-7 of the local database.
- **Speed.** Two new searches on the hosted API took 11.4 and 14.0 s, and an exact repeat
  0.7 s. These are single measurements, not a load test. The API and database are in
  neighbouring regions on purpose: with the API on a laptop in India, one new search took
  16.3 s, about 7 s of it waiting for the database.
- **Backend on a laptop:** `./tunnel.sh` shares a local backend through a Cloudflare quick
  tunnel and prints a link with `?api=`.

## 11. Known issues and limitations

| Issue | Effect | Status / fix |
|---|---|---|
| Evaluation task | Title→abstract favours lexical matching (Section 8.3) | Open: add paraphrased topic queries |
| Grounding precision | Every stored summary tested has a flagged term; how many flags are right is unknown | Open: label the 100-flag sheet by hand |
| Default encoder | MiniLM ranks worse than e5-small and gte-small | Open: switching means re-embedding and new cache thresholds |
| Warm cache rarely used | Only topics of ≤ 2 words that pass both thresholds are served from stored papers; exact repeats are covered by saved answers | Accepted |
| Free hosting | The API sleeps when idle, and Supabase pauses after about a week of low activity | Accepted for a demo |
| One API instance | Rate limits, arXiv pacing and `/metrics` live in one process's memory | Shared state (e.g. Redis) before adding a second |
| Simultaneous repeats | The same new topic searched twice at the same moment does the work twice | Open: let the second request wait for the first |
| Access | `/search` has no sign-in | Limits of 10 per visitor and 30 in total per minute; private `/docs` and `/metrics` |
| One vector per paper | Switching `EMBED_MODEL` overwrites stored vectors | Primary key `(arxiv_id, model_name)` with a migration |
| Fixed dimension | The pgvector column is 384-d | Parameterise the migration |
| No CI | Tests run only by hand | GitHub Actions for pytest and the frontend build |

Fixed since the first version of this report: search that worked only while a laptop
was running, one round trip per saved row, display order against the fused ranking,
oversized map clusters, arXiv 429 handling (pacing, cooldown, cache, stale fallback), failed
summaries no longer cached, JSON parsing of LaTeX, summary-to-paper alignment,
the arXiv cache key, old-style arXiv IDs and duplicate versions (in code;
existing rows are fixed by the cleanup script), filtered HNSW
search, proxy-header trust in the rate limiter, and CORS limited to this
project's origins.

## 12. Repository layout

```
kavosh/
├── backend/
│   ├── app/            main.py, config.py, arxiv_client.py, embedders.py,
│   │                   embedding_service.py, hybrid.py, llm_service.py,
│   │                   grounding.py, graph.py, telemetry.py, ratelimit.py,
│   │                   pipeline_cache.py, db/
│   ├── alembic/        migrations 0001 to 0003
│   ├── scripts/        Supabase setup and migration, database cleanup SQL
│   ├── Dockerfile      local, with PyTorch
│   ├── Dockerfile.server and requirements-server.txt   the hosted API
│   └── requirements.txt
├── frontend/
│   ├── pages/          _app.tsx (fonts), _document.tsx (lang), index.tsx (all views)
│   ├── components/     ReadingMap.tsx, Motion.tsx
│   ├── lib/api.ts      types and backend address
│   └── styles/         globals.css (design tokens)
├── eval/               dataset, noise, metrics, systems, benchmark,
│                       calibration, embedding map; results/ committed
├── tests/              pytest suite
├── qa/                 live regression script
├── docs/               NOISE_STUDY.md, DESIGN.md
├── specs/              earlier design notes
├── docker-compose.yml, dev.sh, tunnel.sh, .env.example
└── README.md, REPORT.md
```
