from typing import Any
from langfuse import Langfuse

from config import settings


class ObservabilityTracker:
    def __init__(self, client: Any | None = None) -> None:
        self._client = client
        self._initialized = client is not None

    @property
    def client(self) -> Any | None:
        if not self._initialized:
            self._initialized = True
            if settings.langfuse_public_key and settings.langfuse_secret_key:
                self._client = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
        return self._client

    def log_rag_trace(
        self,
        clean_query: str,
        pii_redacted_count: int,
        retrieved_tickets: list[dict[str, Any]],
        diagnosis: dict[str, Any],
        citations_verified: bool,
        latency_ms: float,
    ) -> None:
        if self.client is None:
            return

        trace = self.client.trace(
            name="itsm_rag_diagnose",
            input={"clean_query": clean_query},
            output=diagnosis,
            metadata={
                "pii_redacted_count": pii_redacted_count,
                "citations_verified": citations_verified,
                "latency_ms": latency_ms,
                "model": settings.gemini_model,
            },
        )
        trace.span(
            name="hybrid_retrieval_and_rerank",
            input={"query": clean_query},
            output={"top_tickets": retrieved_tickets},
        )
        trace.generation(
            name="gemini_structured_diagnosis",
            model=settings.gemini_model,
            input=clean_query,
            output=diagnosis,
        )
        trace.score(
            name="citations_verified",
            value=1.0 if citations_verified else 0.0,
        )
        self.client.flush()