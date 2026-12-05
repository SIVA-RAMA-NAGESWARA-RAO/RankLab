# RankLab — job recommendation & ranking with offline evaluation

An end-to-end recommender: **synthetic data → hybrid retrieval (BM25 + sentence-embedding vectors) → LightGBM LambdaRank reranker → time-split offline evaluation → FastAPI with per-recommendation explanations.** One command reproduces everything.

```
python -m src.pipeline     # data -> embeddings -> retrieval -> features -> train -> eval -> reports/RESULTS.md
```

## Problem

Given a user and "now", return the top-k open jobs most likely to get a click/apply, and say *why*.
This is the classic two-stage retrieval → ranking setup: a cheap recall-oriented retriever narrows ~1.2k open jobs to 300 candidates, a learned ranker orders them using richer user×job×history features.

## Data (`data/generate.py`)

Synthetic but structured so each signal has to be *learned*, and seeded so it is reproducible.

| | |
|---|---|
| Users / jobs / interactions | 2,000 / 5,000 / 200,000 (skip / click / apply) over 120 days |
| Job attributes | title, free-text description, skills (8 families with overlapping vocabularies), city, remote flag, seniority (5), company size (3), posted/expires day |
| User attributes | headline, skills, city, open-to-remote, seniority, signup day |
| Hidden (never exported) | job quality; user taste for a secondary job family and company size |
| Feedback | `P(click) = σ(7·skill-Jaccard + location fit + seniority fit + 1.2·e^(−age/12) + quality + hidden taste + noise − b)`; apply ⊂ click. Calibrated to ~12 % click+apply, 2.7 % apply |
| Exposure | what a user *sees* comes from a weak legacy policy: 40 % popularity-biased, 35 % same-family, 25 % uniform |
| Cold start | jobs live 25–50 days (constant stream of new postings); ~15 % of users sign up only during val/test |

Hidden taste can only be inferred from interaction history, so history features carry real (but modest) signal.

### Time-based split — no leakage

Strictly by day, never shuffled: **train** days [0, 84) · **val** [84, 102) (early stopping only) · **test** [102, 120) (evaluated once). Enforced and tested:

* Evaluation unit = a *session*, i.e. one (user, day) with ≥ 1 click/apply. Relevant = that session's clicks/applies.
* Every feature for a session on day *d* is computed **as of d**: popularity counters and user-history aggregates use only interactions with `day < d` (`tests/test_features.py::test_features_do_not_change_when_the_future_is_removed` deletes the future and checks the features are bit-identical).
* Candidates are only jobs open on day *d*.
* The ranker is trained on train sessions only; val sessions only choose the number of trees.

## Approach

| Stage | What | Where |
|---|---|---|
| Embeddings | `all-MiniLM-L6-v2` sentence embeddings of user profile text and job text (TF-IDF+SVD "lsa" fallback for tests/CI smoke) | `src/embeddings.py` |
| Baseline A | Popularity: weighted clicks/applies in the last 14 days among open jobs | `src/baselines.py` |
| Baseline B | Cosine(user-profile embedding, job embedding) over all open jobs | `src/baselines.py` |
| Retrieval | BM25 (own sparse-matrix implementation) + dense cosine, fused with Reciprocal Rank Fusion → top-300. Query = profile (+ top history skills / history embedding when the user has history) | `src/retrieval.py` |
| Features (28) | skill Jaccard/overlap, location match, seniority diff, job age / recency / days-to-expiry, popularity (14 d, all-time, smoothed CTR, impressions), embedding sim, BM25, RRF, **history aggregates** (counts, CTR, apply rate, category/size/city affinity, seniority gap, history-skill and history-embedding similarity), user tenure. Missing history = `NaN` (not 0) | `src/features.py` |
| Ranker | LightGBM `LGBMRanker`, `lambdarank`, graded labels (skip 0 / click 1 / apply 2, gains 0/1/3), early stopping on val nDCG@10 | `src/ranker.py` |
| Explanations | LightGBM `pred_contrib` (exact TreeSHAP) → top-3 features per recommended job | `src/system.py`, `src/api.py` |
| Evaluation | Recall@10, MRR, nDCG@10, MAP, bootstrap CIs, paired bootstrap tests, ablations, cold-start slices | `src/evaluate.py`, `src/pipeline.py`, `src/report.py` |

One design lesson baked into the code: training the ranker on retrieved candidates **plus** shown-but-not-retrieved impressions made `rrf` carry ~70 % of the importance — those extra rows are much more often positive *and* have a low retrieval score, a shortcut that doesn't exist at serving time. Training on exactly the served candidate distribution fixed it (see `build_ranking_frame` docstring).

## Results (test split: 4,699 sessions)

Full report with CIs, ablation, retrieval breakdown and cold-start tables: [`reports/RESULTS.md`](reports/RESULTS.md).

| Model | Recall@10 | MRR | nDCG@10 | MAP |
|---|---|---|---|---|
| A: Popularity (14 d trending) | 0.0447 | 0.0265 | 0.0248 | 0.0236 |
| B: Embedding cosine | 0.0758 | 0.0382 | 0.0380 | 0.0359 |
| Hybrid retrieval only (BM25+vector, RRF) | 0.0845 | 0.0443 | 0.0434 | 0.0411 |
| **Candidate: Hybrid + LambdaRank** | **0.1378** | **0.0641** | **0.0677** | **0.0603** |

Candidate vs strongest baseline (B): **+78 % nDCG@10**, +82 % Recall@10; paired bootstrap Δ nDCG@10 = +0.030, 95 % CI [+0.023, +0.036]. The reranker alone adds +56 % nDCG@10 over its own retrieval stage.
Absolute numbers are small because each session has ~1–2 positives among ~1.2k open jobs; compare models, not absolutes.

**Cold start** (details in RESULTS.md): the candidate's advantage grows with history — −4 % vs B for brand-new users (only 145 sessions, within noise → "no clear gain"), +44 % for 1–4 prior positives, +89 % for 5+. For *new jobs* (≤ 3 days old, no interaction history) popularity recall is 0 while the candidate keeps Recall@10 ≈ 0.12 from content/recency/retrieval signals.

## How to run

```bash
cd ranklab
pip install -r requirements.txt
pip install -r requirements-sbert.txt --extra-index-url https://download.pytorch.org/whl/cpu   # real sentence embeddings

python -m src.pipeline                 # ~2 min on 4 CPUs; writes data/*.jsonl, artifacts/, reports/
python -m pytest                       # 35 tests, ~4 s (uses the offline LSA embedder)

uvicorn src.api:app --port 8000
curl "localhost:8000/recommend?user_id=u0042&k=10"
```

Fast variant without torch (used in CI): `python -m src.pipeline --small --embedder lsa --data-dir /tmp/d --artifacts-dir /tmp/a --reports-dir /tmp/r`.

Docker (trains at build time, serves on :8000):

```bash
docker build -t ranklab . && docker run -p 8000:8000 ranklab
```

### API

`GET /recommend?user_id=u0042&k=10[&as_of_day=N]` →

```json
{"user_id":"u0042","as_of_day":120,"cold_start":false,"n_candidates":300,
 "items":[{"rank":1,"job_id":"j04823","title":"Intern AppSec Engineer","city":"Zurich","score":0.4943,
           "top_features":[{"feature":"loc_match","value":0.5,"contribution":0.2342},
                           {"feature":"jaccard","value":0.6,"contribution":0.2287},
                           {"feature":"bm25","value":23.4156,"contribution":0.1689}]}]}
```

Contributions are raw-score TreeSHAP values (positive = pushes the job up; they sum with the bias to the score — tested). Already-applied jobs are filtered out. Unknown user → 404; model missing → 503; `GET /health`. ~13 ms/request locally.

## Repo layout

```
data/generate.py            synthetic dataset (+ users/jobs/interactions.jsonl, meta.json when generated)
src/{embeddings,retrieval,features,baselines,ranker,evaluate,system,report,pipeline,api}.py
tests/                      data, features (incl. leakage), retrieval, evaluation metrics, ranker + API
reports/RESULTS.md          generated, committed
Dockerfile  .github/workflows/ci.yml
```

CI (`.github/workflows/ci.yml`): pytest → small pipeline smoke → live API smoke → `docker build` + run + `curl /recommend`.

## Limitations (honest list)

* **Synthetic data.** I wrote the process that generates the feedback, so lifts show the pipeline recovers real structure, not that it transfers to production traffic. The popularity features partly proxy the hidden job-quality term.
* **Exposure/selection bias.** Only shown jobs can be clicked and the logging policy is biased; metrics are computed on logged positives without counterfactual (IPS/doubly-robust) correction.
* **Retrieval ceiling.** Recall@300 ≈ 0.71, so ~29 % of positives can never be ranked. Hybrid RRF did *not* beat BM25-only on Recall@300 (0.714 vs 0.715); its gain is in top-of-list quality. Retrieval is brute force — a real system would use ANN (FAISS/HNSW) and per-field BM25.
* **Single seed, session-level CIs only.** Intervals capture session sampling noise, not data-generation or training variance. Ablation deltas of ~1–2 % are within noise.
* **Sessions = (user, day)** weighs heavy users more. Training uses a 8,000-session sample of train days; no hyper-parameter search beyond early stopping.
* The model is trained once offline; there's no online learning, position-bias model, diversity re-ranking or business rules.
* User cold-start segment has only 145 test sessions — directionally interesting, statistically weak.


## Career intelligence workspace

The Next.js site now includes a separate career workspace backed by FastAPI:

- Save a structured profile (skills, headline, target roles and project evidence).
- Save job descriptions and extract a bounded skills taxonomy.
- Compare explicit profile evidence with requirements; report matched and missing/unverified skills.
- Generate a short, skill-gap-driven learning plan.
- Run an auditable tool sequence: get_profile → analyze_job_description → build_learning_plan.
- Delete the saved profile, job descriptions and agent run history from the workspace.

### Career API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /career/health | Career storage and tool readiness |
| PUT | /career/profile | Create/update profile |
| GET | /career/profile/{user_id} | Read profile |
| DELETE | /career/profile/{user_id} | Delete profile and related memory |
| POST | /career/jobs | Save and analyse a job description |
| GET | /career/jobs/{job_id}?user_id=... | Read a saved job |
| POST | /career/agent | Run the bounded career tool orchestrator |
| GET | /career/evaluate | Run deterministic skill-extraction regression checks |

The core agent is deterministic and does not require a paid model key. An optional OpenAI-compatible chat-completions adapter can be enabled by setting all three server-side variables: RANKLAB_LLM_BASE_URL, RANKLAB_LLM_API_KEY, and RANKLAB_LLM_MODEL. It exposes only three allow-listed read/analysis/planning tools, limits the tool loop to three rounds, applies a timeout, and falls back to deterministic output when the provider is missing or unavailable. Never commit the API key or expose it to the browser.

### Memory and deployment notes

Career records are stored in SQLite. Set RANKLAB_CAREER_DB to a path on a persistent mounted volume to retain them across container replacement. The default data/career.sqlite3 path is suitable for local development, but a free Render instance has an ephemeral filesystem: do not assume memory survives a redeploy or instance replacement until a persistent database/volume is configured. The workspace creates a random browser-side opaque ID; it is a bearer identifier, not account authentication. Anyone who obtains it may access that profile. If the optional LLM adapter is enabled, the user prompt and relevant profile/job evidence are sent to the configured model provider. Do not store passwords, government IDs, payment details, or other sensitive data.

### Persistent career storage (production)

The career API supports PostgreSQL through the server-only `RANKLAB_DATABASE_URL` environment variable. When it is absent, local development and tests continue to use SQLite. In production, provision the private `ranklab_private` schema and a least-privilege login role before enabling PostgreSQL; the runtime role needs only schema usage and CRUD on the three career tables, not schema ownership. The API verifies the schema at startup and does not run DDL with its runtime credentials.

For Render's IPv4 network, use the Supabase shared pooler in **session mode** (port 5432), copied from the project's Connect dialog. Use the custom role plus project reference as the pooler username, keep the password URL-encoded, and set the complete URI as `RANKLAB_DATABASE_URL` on the Render API service. Never place the URI in frontend variables or commit it. The private schema is not exposed through the Supabase Data API; the API service connects directly through the pooler.

### Evaluation boundary

The included skill-extraction-regression-v1 suite is a small deterministic regression check, not a measured LLM benchmark. The recommender's existing offline ranking metrics remain separate from career-agent quality checks. No job-match score is an ATS score, hiring probability, or claim of interview success. Missing skills mean they were not found in the supplied profile text, not that the candidate cannot perform them.
