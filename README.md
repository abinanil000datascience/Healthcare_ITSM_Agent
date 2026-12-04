# Healthcare ITSM Copilot

A RAG service that diagnoses IT incidents for a healthcare environment. It takes a raw incident log, redacts personal data, retrieves similar historical tickets with hybrid search, reranks them, and asks an LLM for a structured, citation-checked diagnosis.

> **Status: portfolio project. Data is synthetic.** All tickets, benchmarks and evaluation results below come from generated data (seeded, reproducible). This is not a certified HIPAA system. Do not send real patient data to it.

## What it does

```mermaid
flowchart LR
    A[Incident log] --> B[Prompt-injection check]
    B --> C[PII redaction<br/>Presidio + spaCy]
    C --> D[Vector search<br/>pgvector HNSW]
    C --> E[Full-text search<br/>tsvector + GIN]
    D --> F[RRF fusion]
    E --> F
    F --> G[Cross-encoder rerank<br/>top 20 to top 5]
    G --> H[Gemini structured output<br/>Pydantic validation + retry]
    H --> I[Citation verification]
    I --> J[JSON diagnosis]
    H -.-> K[Langfuse trace]
```

1. **Guardrails:** regex-based prompt-injection filter (returns HTTP 400), then Presidio + spaCy PII redaction (names, emails, phones, SSNs, plus a custom MRN recognizer) before anything is embedded, sent to the LLM or logged.
2. **Hybrid retrieval:** pgvector HNSW (cosine) and PostgreSQL full-text search (`tsvector`, GIN index, `ts_rank_cd`), fused with Reciprocal Rank Fusion (k=60). Note: Postgres full-text ranking is not BM25.
3. **Reranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2` rescored the top 20 candidates; top 5 are returned. If nothing clears the score threshold the API returns 404 ("no confident match") instead of guessing.
4. **Grounded generation:** Gemini returns JSON that must match a Pydantic schema (category, severity, root cause, resolution steps, confidence, cited ticket IDs). Invalid output is retried with the validation error fed back. Cited IDs that were not in the retrieved context are removed and confidence is capped.
5. **Observability:** each request is traced to Langfuse (PII-redacted query, retrieved tickets, diagnosis, citation score, latency) in a background task. Without Langfuse keys, tracing is a no-op.

## Tech stack

Python 3.12, FastAPI, Pydantic v2, SQLAlchemy, PostgreSQL 16 + pgvector, sentence-transformers (`all-MiniLM-L6-v2`, 384 dim), Presidio, spaCy, Google Gemini API (`google-genai`), Langfuse, RAGAS, Streamlit, pytest, Docker, Docker Compose, AWS EC2 (Ubuntu), GitHub Actions, Jenkins.

## Project structure

```
main.py                    FastAPI app (/health, /api/v1/diagnose)
config.py                  Settings from environment variables (.env)
schemas.py                 Request/response and LLM output schemas
database_setup.py          Schema: HNSW + GIN indexes (use --reset to drop and recreate)
ingest_data.py             Synthetic ticket generator + batched embedding + ingest
services/
  guardrails.py            Prompt-injection filter, Presidio PII redaction
  retrieval.py             Vector + full-text search, RRF, cross-encoder rerank
  rag_engine.py            Gemini structured generation, retry, citation check
  observability.py         Langfuse tracing
app.py                     Streamlit dashboard
benchmarks/
  benchmark_retrieval.py   Exact scan vs HNSW, vector vs hybrid vs hybrid+rerank
  eval_ragas.py            RAGAS metrics with a faithfulness gate
  golden_queries.json      Golden queries (expected error code per query)
  retrieval_results.json   Saved benchmark output
  ragas_results.json       Saved RAGAS output
tests/                     12 pytest tests
Dockerfile, docker-compose.yml, Jenkinsfile, .github/workflows/ci.yml
```

## Quick start

**1. Configure**
```bash
cp .env.example .env
# edit .env: set POSTGRES_PASSWORD, GEMINI_API_KEY (and optional Langfuse keys)
```
Never commit `.env`. It is in `.gitignore`.

**2. Run with Docker Compose (API + pgvector)**
```bash
docker compose up -d --build
docker compose exec api python database_setup.py
docker compose exec api python ingest_data.py --count 10000
```
The first request downloads the embedding and reranker models, so it is slow.

**Or run locally**
```bash
docker compose up -d db
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python database_setup.py
python ingest_data.py --count 10000
uvicorn main:app --reload
streamlit run app.py        # dashboard in a second terminal
```

**3. Try it**
```bash
curl -X POST http://localhost:8000/api/v1/diagnose \
  -H "Content-Type: application/json" \
  -d '{"description": "Webhook delivery failed with 503 on /api/v1/patient/sync, PgBouncer saturated. Reported by John Smith, MRN-4829104", "top_k": 5}'
```
Response fields: `status`, `latency_ms`, `pii_redacted_count`, `citations_verified`, `diagnosis` (category, severity, root_cause, resolution_steps, confidence_score, cited_ticket_ids, insufficient_context) and `retrieved_context` (tickets with `rrf_score` and `rerank_score`).

| Status | Meaning |
|---|---|
| 200 | Diagnosis returned |
| 400 | Prompt injection detected |
| 404 | No confident historical match |
| 422 | Invalid request (description 5-4000 chars, top_k 1-10) |
| 500 | Internal error (for example LLM validation failed after retries) |

## Tests and CI

```bash
pytest -v
```
12 tests cover RRF fusion, citation verification, mocked Gemini parsing, the 404 path, prompt-injection and PII guardrails, and the Langfuse tracker. GitHub Actions (`ci.yml`) and the `Jenkinsfile` run the tests and build the Docker image. There is no automated deployment step yet, and the RAGAS gate is run manually (it needs a Gemini key).

## Benchmarks (synthetic data)

Reproduce with:
```bash
python benchmarks/benchmark_retrieval.py
python benchmarks/eval_ragas.py        # needs GEMINI_API_KEY, exits non-zero if the gate fails
```

**Setup:** 10,000 synthetic tickets, 20 golden queries, 384-dim embeddings, HNSW `m=16, ef_construction=64`. Hardware: 11th Gen Intel Core i5-1135G7 (Windows, local Docker).

**Latency, top-5 cosine search**

| | Average | p95 |
|---|---|---|
| Exact (sequential) scan | 182.48 ms | 226.22 ms |
| HNSW index scan | 62.19 ms | 151.95 ms |
| **Speedup (average)** | **2.93x** | |

**Retrieval quality (20 golden queries, correct = expected error code in top 5 / reciprocal rank)**

| Method | Recall@5 | MRR |
|---|---|---|
| Vector only | 0.10 | 0.10 |
| Hybrid (vector + full-text, RRF) | 0.85 | 0.475 |
| Hybrid + cross-encoder rerank | 0.85 | 0.85 |

**RAGAS (5 samples)**

| Metric | Score |
|---|---|
| Faithfulness | 0.867 (gate 0.75, passed) |
| Answer relevancy | 0.682 |
| Context recall | 1.0 |

### How to read these numbers
- The data is synthetic and the golden queries are built around error codes, which exact keyword matching handles well. That is why vector-only scores so low and hybrid so much higher. Expect smaller gains on real, messier tickets.
- 20 retrieval queries and 5 RAGAS samples are small. Treat the results as a working evaluation harness, not as proof of production accuracy.
- The speedup compares an HNSW index scan with a forced sequential scan on this machine. It depends on hardware, dataset size and `ef_search`.

## Deploying on AWS EC2 (Ubuntu)

1. Launch an Ubuntu 22.04 instance (`t3.micro`, 1 GB RAM, 20 GB EBS volume). The `Dockerfile` installs CPU-only PyTorch (`--index-url https://download.pytorch.org/whl/cpu`) to avoid pulling ~3.5 GB of unused NVIDIA CUDA libraries and exhausting disk space.
2. Install Docker and the Compose plugin, clone the repo, and create `.env` (`chmod 600 .env`).
3. Security group: allow SSH (port 22) from your IP only, and port 8000 only for the clients that need it. **Do not open 5432 to the internet** (and remove the `5432:5432` port mapping from `docker-compose.yml` for production).
4. `docker compose up -d --build`, then run the init and ingest commands above.
5. Add swap if the instance has little RAM (configured a 2 GB persistent swap file via `fallocate`, `mkswap`, `swapon`, and `/etc/fstab` to prevent OOM kills on `t3.micro`).

## Limitations

- Synthetic data only; not validated on real incident data.
- The prompt-injection filter is a small set of regexes. It will miss paraphrased attacks.
- PII redaction (NER plus patterns) can miss entities and can over-redact technical terms. A tech allow-list reduces this. It is not a compliance control.
- The API has no authentication or rate limiting yet.
- The container currently runs as root (CPU-only PyTorch is already enabled to keep image size down).
- Langfuse SDK is pinned to v2 (`<3.0`). Check the Gemini model id in `.env.example` against Google's current model list.
- There is no fine-tuned model in this repository. Generation uses the Gemini API.

## Roadmap

- Larger golden set (50+ queries) and 50+ RAGAS samples, add context precision, run the gate in CI.
- API key auth, rate limiting, and a non-root container user in the `Dockerfile`.
- Redis semantic cache, OpenTelemetry tracing.
- Deployment step in CI (build, push, deploy to EC2).
- Optional: fine-tune a small open model on the synthetic tickets and compare cost and accuracy against the API model, with the training notebook committed.
