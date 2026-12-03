from google import genai
from google.genai import types
from pydantic import ValidationError

from config import settings
from schemas import LLMDiagnosisOutput
from services.retrieval import RetrievedTicket

SYSTEM_PROMPT = """You are an Enterprise Healthcare ITSM Copilot.
Analyze the incoming incident log using ONLY the provided historical tickets.
Rules:
1. Never invent ticket IDs. Only cite IDs present in the provided context.
2. If the provided tickets do not match the incident, set insufficient_context=true and confidence_score <= 0.3.
3. Return strict JSON matching the required schema."""


def verify_citations(
    diagnosis: LLMDiagnosisOutput,
    retrieved_tickets: list[RetrievedTicket],
) -> tuple[LLMDiagnosisOutput, bool]:
    """Deterministic check: ensure every cited_ticket_id exists in retrieved context."""
    valid_ids = {t.id for t in retrieved_tickets}
    hallucinated = [tid for tid in diagnosis.cited_ticket_ids if tid not in valid_ids]

    if hallucinated:
        cleaned_ids = [tid for tid in diagnosis.cited_ticket_ids if tid in valid_ids]
        updated = diagnosis.model_copy(
            update={
                "cited_ticket_ids": cleaned_ids,
                "confidence_score": min(diagnosis.confidence_score, 0.4),
            }
        )
        return updated, False

    return diagnosis, True


class ITSMRAGEngine:
    def __init__(self, client: genai.Client | None = None) -> None:
        self._client = client

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            if not settings.gemini_api_key:
                raise ValueError("GEMINI_API_KEY is missing in .env")
            self._client = genai.Client(api_key=settings.gemini_api_key)
        return self._client

    def _build_prompt(self, incident: str, tickets: list[RetrievedTicket]) -> str:
        context_blocks = [
            f"[Ticket ID: {t.id} | Error Code: {t.error_code}]\n"
            f"Description: {t.incident_description}\n"
            f"Verified Resolution: {t.resolution}"
            for t in tickets
        ]
        context_str = "\n\n".join(context_blocks)
        return (
            f"INCOMING INCIDENT:\n{incident}\n\n"
            f"HISTORICAL TICKETS:\n{context_str}\n\n"
            "Generate the structured diagnosis JSON."
        )

    def generate_diagnosis(
        self,
        incident: str,
        tickets: list[RetrievedTicket],
        max_retries: int = 2,
    ) -> tuple[LLMDiagnosisOutput, bool]:
        prompt = self._build_prompt(incident, tickets)
        last_error: Exception | None = None

        for attempt in range(max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=settings.gemini_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_schema=LLMDiagnosisOutput,
                    ),
                )
                parsed = LLMDiagnosisOutput.model_validate_json(response.text)
                return verify_citations(parsed, tickets)
            except (ValidationError, ValueError) as exc:
                last_error = exc
                prompt += f"\n\nPrevious output failed validation: {exc}. Fix the JSON strictly."

        raise RuntimeError(f"LLM failed structured validation after {max_retries + 1} attempts: {last_error}")