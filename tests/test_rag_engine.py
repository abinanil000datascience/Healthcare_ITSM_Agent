from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from main import app
from schemas import LLMDiagnosisOutput
from services.rag_engine import ITSMRAGEngine, verify_citations
from services.retrieval import RetrievedTicket

client = TestClient(app)


def _sample_ticket() -> RetrievedTicket:
    return RetrievedTicket(
        id=42,
        error_code="ERR_HL7_9042",
        incident_description="Mirth Connect rejected HL7 ADT^A08",
        resolution="Enable lenient PID-3 parsing and replay DLQ.",
        rrf_score=0.032,
        rerank_score=6.5,
    )


def test_verify_citations_flags_hallucinated_id():
    diag = LLMDiagnosisOutput(
        category="Clinical/HL7",
        severity="P2-High",
        root_cause="Malformed PID-3 segment.",
        resolution_steps=["Enable lenient parsing."],
        confidence_score=0.95,
        cited_ticket_ids=[42, 9999],  # 9999 is hallucinated
    )
    cleaned, verified = verify_citations(diag, [_sample_ticket()])
    assert verified is False
    assert cleaned.cited_ticket_ids == [42]
    assert cleaned.confidence_score <= 0.4


def test_rag_engine_parses_mocked_gemini_json():
    fake_json = (
        '{"category":"Clinical/HL7","severity":"P2-High",'
        '"root_cause":"Malformed PID-3","resolution_steps":["Replay DLQ"],'
        '"confidence_score":0.92,"cited_ticket_ids":[42],"insufficient_context":false}'
    )
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value.text = fake_json

    engine = ITSMRAGEngine(client=mock_client)
    diag, verified = engine.generate_diagnosis("HL7 error", [_sample_ticket()])

    assert verified is True
    assert diag.cited_ticket_ids == [42]
    assert diag.category == "Clinical/HL7"


def test_diagnose_endpoint_returns_404_not_500_when_no_match():
    with patch("main.retriever.search_and_rerank", return_value=[]):
        resp = client.post("/api/v1/diagnose", json={"description": "completely unrelated gibberish xyz"})
    assert resp.status_code == 404