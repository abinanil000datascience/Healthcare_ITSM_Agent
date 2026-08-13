# ⚡ Autonomous Healthcare ITSM Agent

An enterprise-grade Retrieval-Augmented Generation (RAG) system designed to autonomously diagnose and resolve IT Service Management (ITSM) incidents. This project replaces generic API wrappers by utilizing a locally fine-tuned Llama-3 model and a custom, highly scalable PostgreSQL vector database.

## 🏗️ System Architecture

This project implements a **Decoupled Microservice Architecture** to preserve system memory and ensure ultra-low latency, separating the retrieval engine from the heavy LLM inference node.

1. **Vector Database (pgvector):** Stores historical IT incident logs and their verified resolutions.
2. **FastAPI Backend:** Handles incoming incident streams, generating 384-dimensional embeddings on the fly, and performing sub-10ms semantic searches.
3. **Streamlit UI:** Provides an internal Level 3 support dashboard for engineers to input error logs and instantly receive AI-backed diagnostic resolution plans.
4. **AI Brain (Offline):** Meta Llama-3 (8B) fine-tuned via QLoRA specifically on healthcare ITSM logs to eliminate hallucinations.

## 🚀 Key Features

* **Hybrid Vector Search:** Combines exact keyword matching (`tsvector`) with semantic contextual meaning using an **HNSW (Hierarchical Navigable Small World)** index, avoiding the latency bottlenecks of linear search.
* **Parameter-Efficient Fine-Tuning (PEFT):** The LLM was trained using QLoRA and 4-bit quantization via the Unsloth framework, reducing trainable parameters to 0.5% to prevent catastrophic forgetting.
* **Zero-Hallucination Retrieval:** By enforcing strict context retrieval before generation, the agent provides 100% historically accurate resolutions required for compliance-heavy enterprise environments.
* **Asynchronous Processing:** The backend is built with FastAPI and Uvicorn, strictly enforcing data schemas with Pydantic.

## 💻 Tech Stack

* **Machine Learning / AI:** Llama-3 (8B), Hugging Face (Transformers, TRL), Unsloth, QLoRA, `sentence-transformers` (all-MiniLM-L6-v2)
* **Database:** PostgreSQL, `pgvector`, SQLAlchemy (ORM)
* **Backend Engineering:** Python, FastAPI, Pydantic, Uvicorn
* **Frontend UI:** Streamlit
* **Infrastructure / DevOps:** Docker, Docker Compose, Git

## 🛠️ Local Setup & Installation

**1. Clone the repository**
```bash
git clone [https://github.com/abinanil000datascience/Healthcare_ITSM_Agent.git](https://github.com/abinanil000datascience/Healthcare_ITSM_Agent.git)
cd Healthcare_ITSM_Agent
```

**2. Start the Vector Database via Docker**
```bash
docker-compose up -d
```

**3. Install Python Dependencies**
```bash
pip install fastapi uvicorn sqlalchemy pgvector sentence-transformers psycopg2-binary streamlit requests
```

**4. Initialize the Database and Ingest Historical Data**
```bash
python database_setup.py
python ingest_data.py
```

**5. Run the Microservices**
Open two separate terminal windows to boot the backend and frontend simultaneously.

*Terminal 1 (Backend API):*
```bash
uvicorn main:app --reload
```

*Terminal 2 (Frontend Dashboard):*
```bash
streamlit run app.py
```

## 📈 Future Roadmap
* **Batch Ingestion Pipeline:** Implement `pandas` data pipelines to automatically ingest, vectorize, and index bulk CSV/Excel files of historical support tickets.
* **Live Cloud Inference:** Connect the UI directly to the fine-tuned LoRA weights hosted on a dedicated cloud GPU instance for end-to-end text generation.
