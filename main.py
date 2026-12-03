import asyncio
import time

from fastapi import BackgroundTasks, FastAPI, HTTPException

from schemas import DiagnoseResponse, RetrievedContextItem, TicketQuery
from services.guardrails import PIIGuardrail, detect_prompt_injection
from services.observability import ObservabilityTracker
from services.rag_engine import ITSMRAGEngine
from services.retrieval import HybridRetriever

app = FastAPI(title="Enterprise Healthcare ITSM Copilot", version="2.2.0")

pii_guardrail = PIIGuardrail()
retriever = HybridRetriever()
rag_engine = ITSMRAGEngine()
tracker = ObservabilityTracker()


@app.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/diagnose", response_model=DiagnoseResponse)
async def diagnose_incident(
    query: TicketQuery,
    background_tasks: BackgroundTasks,
) -> DiagnoseResponse:
    start_time = time.perf_counter()
    try:
        # 1. Prompt-injection pre-flight check
        if detect_prompt_injection(query.description):
            raise HTTPException(
                status_code=400,
                detail="Request blocked: potential prompt injection detected.",
            )

        # 2. PII/PHI redaction BEFORE retrieval or external LLM call
        redaction = await asyncio.to_thread(pii_guardrail.redact, query.description)
        clean_description = redaction.sanitized_text

        # 3. Non-blocking 3-stage retrieval (HNSW + TSVECTOR GIN + RRF + Cross-Encoder)
        tickets = await asyncio.to_thread(
            retriever.search_and_rerank,
            clean_description,
            20,
            query.top_k,
            -2.0,
        )

        if not tickets:
            raise HTTPException(
                status_code=404,
                detail="No confident historical match found above threshold.",
            )

        # 4. Non-blocking grounded LLM generation with Pydantic validation & citation check
        diagnosis, citations_ok = await asyncio.to_thread(
            rag_engine.generate_diagnosis,
            clean_description,
            tickets,
        )

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        retrieved_items = [
            RetrievedContextItem(
                ticket_id=t.id,
                error_code=t.error_code,
                incident_description=t.incident_description,
                resolution=t.resolution,
                rrf_score=t.rrf_score,
                rerank_score=t.rerank_score,
            )
            for t in tickets
        ]

        # 5. Non-blocking Langfuse trace logging (0ms added to response latency)
        background_tasks.add_task(
            tracker.log_rag_trace,
            clean_description,
            redaction.entities_redacted,
            [item.model_dump() for item in retrieved_items],
            diagnosis.model_dump(),
            citations_ok,
            latency_ms,
        )

        return DiagnoseResponse(
            status="success",
            latency_ms=latency_ms,
            pii_redacted_count=redaction.entities_redacted,
            citations_verified=citations_ok,
            diagnosis=diagnosis,
            retrieved_context=retrieved_items,
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Internal RAG error: {exc}")