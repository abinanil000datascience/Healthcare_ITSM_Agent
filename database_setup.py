from sqlalchemy import create_engine, Column, Integer, String, Text, Computed, text
from sqlalchemy.orm import declarative_base, sessionmaker
from pgvector.sqlalchemy import Vector
from sqlalchemy import Index

# 1. Connect to our Dockerized PostgreSQL database
DATABASE_URL = "postgresql+psycopg2://admin:securepassword123@localhost:5432/itsm_database"
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

# 2. Define the Table Schema
class ITSMTicket(Base):
    __tablename__ = "historical_tickets"

    id = Column(Integer, primary_key=True, index=True)
    error_code = Column(String(50), index=True) # E.g., "503 Service Unavailable"
    incident_description = Column(Text, nullable=False)
    resolution = Column(Text, nullable=False)
    
    # 3. The Vector Column (Stores the mathematical meaning of the ticket)
    # We use 4096 dimensions because standard Llama-3/Embedding models use this size.
    embedding = Column(Vector(384)) 

    # 4. The Lexical Column (For exact keyword searches like BM25)
    # This automatically converts the text into searchable keywords (tsvector).
    text_search_vector = Column(
        Text, 
        Computed("to_tsvector('english', incident_description || ' ' || resolution)"),
        index=True
    )

# 5. Create the HNSW Index for ultra-fast vector searching
# HNSW is vastly superior to standard IVF or Linear search for large-scale data.
Index(
    'hnsw_index',
    ITSMTicket.embedding,
    postgresql_using='hnsw',
    postgresql_with={'m': 16, 'ef_construction': 64},
    postgresql_ops={'embedding': 'vector_cosine_ops'} # We use Cosine Similarity for the math
)

# 6. Execute the table creation in the database
if __name__ == "__main__":
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        conn.commit() 
        
    # We must DROP the broken table from the previous failed run first!
    Base.metadata.drop_all(bind=engine)
    
    # NOW we create the fresh, correctly sized table
    Base.metadata.create_all(bind=engine)
    print("Hybrid Database Schema successfully created with HNSW Indexing!")