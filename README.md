# Healthcare ITSM Copilot

**Deterministic RAG Incident Triage Engine** 

An end-to-end, production-deployed AI incident triage copilot designed for healthcare IT operations (EHR, HL7/FHIR, PACS/DICOM, and database infrastructure). It ingests raw ServiceNow alerts or error logs, strips sensitive PII locally, retrieves relevant historical tickets via hybrid vector + lexical search with neural reranking, and generates structured, citation-verified root cause analyses and remediation plans.

---

## Architecture & Pipeline

```text
Incoming Incident Log (Streamlit UI / REST API)
       │
       ▼
[1. Security & Privacy Guardrails]
   ├── Regex Prompt Injection Filter (Blocks malicious payloads with HTTP 400)
   └── Microsoft Presidio + spaCy NER (Redacts Names, Emails, Phones, MRNs locally)
       │
       ▼
[2. Hybrid Retrieval (PostgreSQL 16 + pgvector — 10,000 Synthetic Tickets)]
   ├── Semantic Search: all-MiniLM-L6-v2 (384-dim) + HNSW Index
   ├── Lexical Search: PostgreSQL tsvector + GIN Index
   └── Reciprocal Rank Fusion (RRF, k=60)
       │
       ▼
[3. Neural Reranking & Anti-Hallucination Gate]
   └── Cross-Encoder (ms-marco-MiniLM-L-6-v2)
       └── Rejects out-of-domain queries below confidence threshold (HTTP 404)
       │
       ▼
[4. Grounded Generation & Verification]
   ├── Google Gemini API (Structured Pydantic Output: Severity, Category, RCA, Steps)
   └── Citation Verifier (Validates all cited Ticket IDs against retrieved context)
       │
       ▼
[5. Observability & Monitoring]
   ├── Langfuse Traces (Async via FastAPI BackgroundTasks — 0 ms user latency overhead)
   └── Prometheus /metrics (HTTP latency histograms, request counters, process RAM/CPU)
```

---

## Key Features & Production Engineering

* **Privacy-First PII Redaction:** Automatically masks patient/staff names, emails, phone numbers, and Medical Record Numbers (`MRN-*`) using Microsoft Presidio before any text touches retrieval or external LLM APIs.
* **Prompt Injection & Anti-Hallucination Guardrails:** Blocks prompt injection attempts at the API boundary (`400 Bad Request`) and refuses to guess on out-of-domain queries when cross-encoder relevance falls below threshold (`404 Not Found`).
* **Hardened Multi-Stage Container:** Built with CPU-only PyTorch and an isolated `/opt/venv` inside a slim Python 3.12 runtime image, running as a non-root user with a lean **~421 MB** resident memory footprint on AWS EC2 `t3.micro`.
* **Network Isolation:** PostgreSQL (`5432`) is restricted to the internal Docker network and never exposed publicly; only FastAPI (`8000`) is exposed.
* **Automated CI/CD & Security Scanning:** GitHub Actions runs `pytest`, builds the Docker image, scans for `CRITICAL`/`HIGH` CVEs with **Trivy** (`aquasecurity/trivy-action@v0.35.0`), and automatically deploys to AWS EC2 via SSH with a post-deploy `/health` smoke test.

---

## Performance Benchmarks (AWS EC2 `t3.micro`)

| Metric | Measured Result |
| :--- | :--- |
| **Warm End-to-End Latency** | `~3.15s` (PII redaction + Hybrid DB + Reranker + Gemini) |
| **Resident Memory Footprint** | `~421 MB` (`process_resident_memory_bytes`) |
| **Health Check Latency** | `~17.6 ms` |
| **Observability Overhead** | `0 ms` (async `BackgroundTasks` tracing) |
| **Knowledge Base Size** | `10,000` synthetic healthcare IT tickets |

*(See `benchmarks/retrieval_results.json` for HNSW vs. Exact Scan speedup, Recall@5, and MRR metrics.)*

---

## Tech Stack

* **Backend:** FastAPI, Pydantic, Uvicorn, `prometheus-fastapi-instrumentator`
* **Frontend:** Streamlit (`app.py`)
* **Database & Search:** PostgreSQL 16, `pgvector` (HNSW), `tsvector` (GIN)
* **ML & NLP:** `sentence-transformers` (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`), Microsoft Presidio, spaCy, Google Gemini API
* **Observability:** Langfuse, Prometheus
* **DevOps & Cloud:** Docker, Docker Compose, GitHub Actions, Trivy, AWS EC2 (Ubuntu)

---

## Quick Start (Local Development)

### 1. Prerequisites
* Python 3.12+
* Docker & Docker Compose
* Google Gemini API Key (and optional Langfuse keys)

### 2. Environment Setup
Create a `.env` file in the project root (never commit this file):

```env
GEMINI_API_KEY=your_gemini_api_key_here
DATABASE_URL=postgresql://postgres:postgres@db:5432/itsm_db
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_HOST=https://cloud.langfuse.com
```

### 3. Run the Backend Stack with Docker Compose
```bash
docker compose up -d --build
```
Verify the API is live:
* **Health Check:** `http://127.0.0.1:8000/health`
* **Swagger Docs:** `http://127.0.0.1:8000/docs`
* **Prometheus Metrics:** `http://127.0.0.1:8000/metrics`

### 4. Launch the Streamlit Dashboard
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open `http://localhost:8501`. Point the **FastAPI Backend URL** in the left sidebar to either `http://127.0.0.1:8000` (local) or `http://<YOUR_EC2_IP>:8000` (AWS EC2).

---

## Automated AWS EC2 CI/CD Deployment

Every push to `main` triggers `.github/workflows/ci.yml`:
1. **CI Job (`Test, Build & Security Scan`):** Installs dependencies, runs `pytest`, builds the multi-stage Docker image, and runs a Trivy vulnerability scan.
2. **CD Job (`Deploy to AWS EC2`):** Connects to EC2 via SSH, syncs `origin/main` cleanly (`git fetch` + `git reset --hard`), rebuilds the container stack, prunes dangling images, and verifies `http://localhost:8000/health` returns `200 OK`.

### Required GitHub Repository Secrets
Configure these under **Settings → Secrets and variables → Actions**:

| Secret Name | Description |
| :--- | :--- |
| `EC2_HOST` | Public IPv4 address of your AWS EC2 instance |
| `EC2_USER` | SSH username (e.g., `ubuntu`) |
| `EC2_SSH_KEY` | Full private key contents of your `.pem` file |

### AWS Security Group Rules
* **Port `8000` (Custom TCP):** `0.0.0.0/0` (FastAPI)
* **Port `22` (SSH):** Restrict to **My IP** when not running CI/CD deployments
* **Port `5432` (PostgreSQL):** Closed (internal Docker network only)

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Liveness check (`{"status": "ok"}`) |
| `GET` | `/metrics` | Prometheus-formatted application & runtime metrics |
| `POST` | `/api/v1/diagnose` | Runs PII redaction, hybrid search, reranking, and Gemini diagnosis |

---

## Disclaimer
All 10,000 historical tickets and sample incidents in this repository are **synthetically generated** for software engineering and MLOps demonstration purposes. This project is not a certified HIPAA-compliant production medical system.
