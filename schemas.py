from typing import Literal
from pydantic import BaseModel, Field


class TicketQuery(BaseModel):
    description: str = Field(..., min_length=5, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=10)


class LLMDiagnosisOutput(BaseModel):
    category: Literal["Database", "API/Network", "Auth/Security", "Infrastructure", "Clinical/HL7", "Other"]
    severity: Literal["P1-Critical", "P2-High", "P3-Medium", "P4-Low"]
    root_cause: str = Field(..., min_length=5)
    resolution_steps: list[str] = Field(..., min_length=1)
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    cited_ticket_ids: list[int] = Field(default_factory=list)
    insufficient_context: bool = False


class RetrievedContextItem(BaseModel):
    ticket_id: int
    error_code: str
    incident_description: str
    resolution: str
    rrf_score: float
    rerank_score: float | None = None


class DiagnoseResponse(BaseModel):
    status: str
    latency_ms: float
    pii_redacted_count: int = 0
    citations_verified: bool
    diagnosis: LLMDiagnosisOutput
    retrieved_context: list[RetrievedContextItem]