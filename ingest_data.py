from sqlalchemy.orm import sessionmaker
from sqlalchemy import create_engine
from sentence_transformers import SentenceTransformer
from database_setup import ITSMTicket

# 1. Connect to the Database
DATABASE_URL = "postgresql+psycopg2://admin:securepassword123@localhost:5432/itsm_database"
engine = create_engine(DATABASE_URL)
Session = sessionmaker(bind=engine)
session = Session()

# 2. Load the Embedding Model 
print("Loading Embedding Model...")
embedder = SentenceTransformer('all-MiniLM-L6-v2') 

# 3. Our Mock Healthcare ITSM Data
mock_tickets = [
    {
        "error_code": "503",
        "description": "Webhook delivery failed. Error 503 Service Unavailable. Target endpoint: /api/v1/patient/sync. Retries exhausted.",
        "resolution": "The API gateway reached its max_request_threshold. Increased max_threads and max_connections."
    },
    {
        "error_code": "FATAL_DB",
        "description": "psycopg2.OperationalError: FATAL: remaining connection slots are reserved for non-replication superuser connections.",
        "resolution": "PostgreSQL reached max_connections. Implemented PgBouncer for connection pooling."
    }
]

# 4. Process and Insert Data
print("Embedding and Ingesting Tickets...")
for ticket in mock_tickets:
    # Combine description and resolution for maximum context
    combined_text = ticket["description"] + " " + ticket["resolution"]
    
    # Convert text to a 384-dimensional vector array
    vector_embedding = embedder.encode(combined_text).tolist() 

    # Create the database record
    db_ticket = ITSMTicket(
        error_code=ticket["error_code"],
        incident_description=ticket["description"],
        resolution=ticket["resolution"],
        embedding=vector_embedding
    )
    session.add(db_ticket)

session.commit()
print("Successfully ingested all tickets into the Hybrid Database!")