import re
from dataclasses import dataclass

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|instructions|api\s+key)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(dan|unrestricted|developer\s+mode)", re.IGNORECASE),
    re.compile(r"disregard\s+all\s+rules", re.IGNORECASE),
]

TECH_ALLOW_LIST = [
    "PgBouncer", "PostgreSQL", "Kibana", "Grafana", "Mirth",
    "Orthanc", "FastAPI", "Redis", "Kafka", "WeasyPrint", "Nginx",
]


def detect_prompt_injection(text: str) -> str | None:
    """Return the matched injection pattern if prompt injection is detected, else None."""
    for pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            return pattern.pattern
    return None


@dataclass
class RedactionResult:
    sanitized_text: str
    entities_redacted: int
    entity_types: list[str]


class PIIGuardrail:
    def __init__(self) -> None:
        self._analyzer: AnalyzerEngine | None = None
        self._anonymizer: AnonymizerEngine | None = None

    @property
    def analyzer(self) -> AnalyzerEngine:
        if self._analyzer is None:
            # Explicitly use lightweight en_core_web_sm (~12MB) to avoid CPU OOM
            nlp_config = {
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
            }
            provider = NlpEngineProvider(nlp_configuration=nlp_config)
            nlp_engine = provider.create_engine()

            analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])

            # Custom Healthcare Medical Record Number (MRN) recognizer
            mrn_pattern = Pattern(
                name="mrn_id_pattern",
                regex=r"\b(?:MRN|PAT|PATIENT)[-_]?\d{5,10}\b",
                score=0.9,
            )
            mrn_recognizer = PatternRecognizer(
                supported_entity="MRN_ID",
                patterns=[mrn_pattern],
            )
            analyzer.registry.add_recognizer(mrn_recognizer)
            self._analyzer = analyzer
        return self._analyzer

    @property
    def anonymizer(self) -> AnonymizerEngine:
        if self._anonymizer is None:
            self._anonymizer = AnonymizerEngine()
        return self._anonymizer

    def redact(self, text: str) -> RedactionResult:
        target_entities = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "US_SSN", "MRN_ID"]
        results = self.analyzer.analyze(
            text=text,
            entities=target_entities,
            language="en",
            score_threshold=0.5,
            allow_list=TECH_ALLOW_LIST,
        )
        if not results:
            return RedactionResult(sanitized_text=text, entities_redacted=0, entity_types=[])

        operators = {
            entity: OperatorConfig("replace", {"new_value": f"<{entity}>"})
            for entity in target_entities
        }
        anonymized = self.anonymizer.anonymize(
            text=text,
            analyzer_results=results,
            operators=operators,
        )
        found_types = sorted({r.entity_type for r in results})
        return RedactionResult(
            sanitized_text=anonymized.text,
            entities_redacted=len(results),
            entity_types=found_types,
        )