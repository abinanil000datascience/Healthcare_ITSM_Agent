import sys
from sqlalchemy import Column, Computed, Index, Integer, String, Text, create_engine, text
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import declarative_base, sessionmaker
from pgvector.sqlalchemy import Vector

from config import settings

engine = create_engine(settings.database_url, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
Base = declarative_base()


class ITSMTicket(Base):
    __tablename__ = "historical_tickets"

    id = Column(Integer, primary_key=True, index=True)
    error_code = Column(String(50), index=True, nullable=False)
    incident_description = Column(Text, nullable=False)
    resolution = Column(Text, nullable=False)

    # 384-dim dense vector for semantic search (all-MiniLM-L6-v2)
    embedding = Column(Vector(384), nullable=False)

    # Stored generated TSVECTOR column for PostgreSQL full-text search
    text_search_vector = Column(
        TSVECTOR,
        Computed(
            "to_tsvector('english', coalesce(error_code, '') || ' ' || "
            "incident_description || ' ' || resolution)",
            persisted=True,
        ),
    )


# 1. HNSW index for fast approximate cosine similarity search
Index(
    "hnsw_embedding_idx",
    ITSMTicket.embedding,
    postgresql_using="hnsw",
    postgresql_with={"m": 16, "ef_construction": 64},
    postgresql_ops={"embedding": "vector_cosine_ops"},
)

# 2. GIN index for fast full-text keyword search
Index(
    "gin_text_search_idx",
    ITSMTicket.text_search_vector,
    postgresql_using="gin",
)


def init_db(reset: bool = False) -> None:
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        conn.commit()

    if reset:
        Base.metadata.drop_all(bind=engine)
        print("Dropped existing tables.")

    Base.metadata.create_all(bind=engine)
    print("Database schema ready: HNSW + GIN indexes created.")


if __name__ == "__main__":
    should_reset = "--reset" in sys.argv
    init_db(reset=should_reset)