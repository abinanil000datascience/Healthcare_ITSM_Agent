from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from sentence_transformers import SentenceTransformer
import time

app = FastAPI(title="Autonomous ITSM Agent Backend")
embedder = SentenceTransformer('all-MiniLM-L6-v2')
DATABASE_URL = "postgresql+psycopg2://admin:securepassword123@localhost:5432/itsm_database"
engine = create_engine(DATABASE_URL)

class TicketQuery(BaseModel):
    description: str

@app.post("/api/v1/diagnose")
async def diagnose_incident(query: TicketQuery):
    start_time = time.time()
    try:
        # 1. Vectorize the incoming ticket
        query_vector = embedder.encode(query.description).tolist()
        
        # 2. Hybrid/Semantic Search via pgvector HNSW
        search_query = text("""
            SELECT error_code, incident_description, resolution 
            FROM historical_tickets 
            ORDER BY embedding <=> :vector 
            LIMIT 1;
        """)
        
        with engine.connect() as conn:
            result = conn.execute(search_query, {"vector": str(query_vector)}).fetchone()
            
        if not result:
            raise HTTPException(status_code=404, detail="No historical match found in the vector database.")
            
        process_time = round((time.time() - start_time) * 1000, 2)
        
        # 3. Return the payload to the frontend
        return {
            "status": "success",
            "latency_ms": process_time,
            "retrieved_context": {
                "error_code": result[0],
                "historical_log": result[1],
                "verified_resolution": result[2]
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))