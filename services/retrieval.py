from collections import defaultdict
from dataclasses import dataclass
from typing import Any
import re

from sentence_transformers import CrossEncoder, SentenceTransformer
from sqlalchemy import text

from config import settings
from database_setup import engine


@dataclass
class RetrievedTicket:
    id: int
    error_code: str
    incident_description: str
    resolution: str
    rrf_score: float = 0.0
    rerank_score: float | None = None


def reciprocal_rank_fusion(
    vector_rows: list[dict[str, Any]],
    lexical_rows: list[dict[str, Any]],
    k: int = 60,
    top_n: int = 20,
) -> list[RetrievedTicket]:
    """Fuse two ranked lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[int, float] = defaultdict(float)
    docs_by_id: dict[int, dict[str, Any]] = {}

    for rank, row in enumerate(vector_rows, start=1):
        doc_id = row["id"]
        scores[doc_id] += 1.0 / (k + rank)
        docs_by_id[doc_id] = row

    for rank, row in enumerate(lexical_rows, start=1):
        doc_id = row["id"]
        scores[doc_id] += 1.0 / (k + rank)
        docs_by_id[doc_id] = row

    ranked_ids = sorted(scores.keys(), key=lambda d: scores[d], reverse=True)[:top_n]
    return [
        RetrievedTicket(
            id=doc_id,
            error_code=docs_by_id[doc_id]["error_code"],
            incident_description=docs_by_id[doc_id]["incident_description"],
            resolution=docs_by_id[doc_id]["resolution"],
            rrf_score=round(scores[doc_id], 6),
        )
        for doc_id in ranked_ids
    ]

def _strip_pii_tags(text: str) -> str:
    """Remove Presidio <ENTITY> tags before embedding/reranking so they don't dilute scores."""
    return re.sub(r"\s+", " ", re.sub(r"<[A-Z_]+>", " ", text)).strip()

class HybridRetriever:
    def __init__(
        self,
        embedding_model_name: str = settings.embedding_model,
        reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self._embedder_name = embedding_model_name
        self._reranker_name = reranker_model_name
        self._embedder: SentenceTransformer | None = None
        self._reranker: CrossEncoder | None = None

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self._embedder_name)
        return self._embedder

    @property
    def reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder(self._reranker_name)
        return self._reranker

    def vector_search(self, query_text: str, top_k: int = 20) -> list[dict[str, Any]]:
        query_vec = self.embedder.encode(query_text).tolist()
        sql = text("""
            SELECT id, error_code, incident_description, resolution,
                   1 - (embedding <=> CAST(:vec AS vector)) AS score
            FROM historical_tickets
            ORDER BY embedding <=> CAST(:vec AS vector)
            LIMIT :top_k
        """)
        with engine.connect() as conn:
            rows = conn.execute(sql, {"vec": str(query_vec), "top_k": top_k}).mappings().all()
        return [dict(r) for r in rows]

    def lexical_search(self, query_text: str, top_k: int = 20) -> list[dict[str, Any]]:
        cleaned = _strip_pii_tags(query_text)
        tokens = list(dict.fromkeys(re.findall(r"[A-Za-z0-9_]{2,}", cleaned)))
        if not tokens:
            return []

        or_query = " | ".join(tokens)
        upper_tokens = [t.upper() for t in tokens]

        sql = text("""
            SELECT id, error_code, incident_description, resolution,
                   ts_rank_cd(text_search_vector, to_tsquery('english', :q))
                   + CASE WHEN upper(error_code) = ANY(:upper_tokens) THEN 100.0 ELSE 0.0 END AS score
            FROM historical_tickets
            WHERE text_search_vector @@ to_tsquery('english', :q)
               OR upper(error_code) = ANY(:upper_tokens)
            ORDER BY score DESC
            LIMIT :top_k
        """)
        with engine.connect() as conn:
            rows = conn.execute(
                sql,
                {"q": or_query, "upper_tokens": upper_tokens, "top_k": top_k},
            ).mappings().all()
        return [dict(r) for r in rows]

    def hybrid_rrf_search(
        self, query_text: str, candidate_k: int = 20, top_n: int = 20
    ) -> list[RetrievedTicket]:
        vec_rows = self.vector_search(query_text, top_k=candidate_k)
        lex_rows = self.lexical_search(query_text, top_k=candidate_k)
        return reciprocal_rank_fusion(vec_rows, lex_rows, k=60, top_n=top_n)

    def search_and_rerank(
        self,
        query_text: str,
        candidate_k: int = 20,
        top_k: int = 5,
        min_rerank_score: float = -2.0,
    ) -> list[RetrievedTicket]:
        clean_query = _strip_pii_tags(query_text)
        candidates = self.hybrid_rrf_search(clean_query, candidate_k=candidate_k, top_n=candidate_k)
        if not candidates:
            return []

        pairs = [
            (clean_query, f"{c.error_code}: {c.incident_description} Resolution: {c.resolution}")
            for c in candidates
        ]
        scores = self.reranker.predict(pairs)

        for ticket, score in zip(candidates, scores):
            ticket.rerank_score = round(float(score), 4)

        reranked = sorted(candidates, key=lambda t: t.rerank_score or -999.0, reverse=True)
        return [t for t in reranked[:top_k] if (t.rerank_score or -999.0) >= min_rerank_score]