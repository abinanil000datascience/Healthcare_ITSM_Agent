import argparse
import gc
import json
import random
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer
from sqlalchemy import insert, text

from config import settings
from database_setup import ITSMTicket, engine, init_db

# 20 distinct needle tickets (exact error codes + subtle healthcare IT scenarios)
GOLDEN_NEEDLES = [
    ("ERR_HL7_9042", "HL7 v2 ADT^A08 message rejected by Mirth Connect on port 6661 due to malformed PID-3 segment.", "Enable lenient PID-3 parsing in Mirth channel transformer and replay dead-letter queue.", "Mirth Connect rejects ADT^A08 HL7 message ERR_HL7_9042 malformed PID-3"),
    ("PGB_POOL_503X", "Webhook delivery failed with 503 Service Unavailable on /api/v1/patient/sync after PgBouncer pool saturation.", "Increase PgBouncer default_pool_size to 80 and switch pool_mode to transaction.", "Error PGB_POOL_503X 503 on /api/v1/patient/sync PgBouncer saturated"),
    ("DICOM_PACS_418", "Orthanc PACS C-STORE association aborted during CT scan transfer from Radiology modality.", "Increase DICOM PDU max length to 65536 and restart Orthanc worker service.", "CT scan C-STORE aborted on Orthanc PACS DICOM_PACS_418"),
    ("FHIR_AUTH_401K", "SMART on FHIR OAuth2 token introspection returning 401 invalid_client for Epic sandbox.", "Rotate JWKS public key in Epic App Orchard and clear Redis OAuth cache.", "FHIR_AUTH_401K SMART on FHIR OAuth token 401 invalid_client"),
    ("DNA_SEQ_OOM9", "Genomic FASTQ alignment worker killed with exit code 137 on node-04 during batch variant calling.", "Raise container memory limit to 16Gi and cap BWA-MEM threads to 4.", "Genomic FASTQ worker exit code 137 OOM during variant calling DNA_SEQ_OOM9"),
    ("LAB_S3_403Z", "Diagnostic PDF upload to s3://ddc-lab-reports failed with AccessDenied KMS key policy error.", "Grant kms:GenerateDataKey on the lab-reports CMK to the ingestion IAM role.", "Lab PDF upload AccessDenied KMS error LAB_S3_403Z"),
    ("EHR_LOCK_4001", "PostgreSQL deadlock detected on patient_encounters table during concurrent billing reconciliation.", "Order row updates deterministically by encounter_id and shorten transaction scope.", "Deadlock on patient_encounters during billing reconciliation EHR_LOCK_4001"),
    ("KAFKA_LAG_882", "Consumer group lab-results-ingestor lag exceeded 50,000 messages on partition 3.", "Scale consumer replicas from 2 to 6 and increase max.poll.interval.ms to 600000.", "lab-results-ingestor Kafka consumer lag 50000 partition 3 KAFKA_LAG_882"),
    ("REDIS_EVICT_71", "Session store throwing OOM command not allowed when used memory > maxmemory on Redis cluster.", "Set maxmemory-policy to allkeys-lru and add 24h TTL on cached patient tokens.", "Redis OOM command not allowed maxmemory session store REDIS_EVICT_71"),
    ("TLS_CERT_525", "mTLS handshake failed between clinical portal and external pharmacy API: certificate expired.", "Renew mutual TLS client cert via cert-manager and reload NGINX ingress.", "mTLS handshake failed pharmacy API expired certificate TLS_CERT_525"),
    ("SMTP_RELAY_421", "Appointment reminder emails bouncing with 421 4.7.0 temporary rate limit from SES relay.", "Enable exponential backoff queue in Celery and request SES sending quota bump.", "Appointment reminder email 421 rate limit SES SMTP_RELAY_421"),
    ("ES_SHARD_991", "Kibana diagnostic log search failing with unassigned shards and cluster status RED.", "Free disk space below 85% watermark on data-node-2 and trigger shard reroute.", "Kibana log search unassigned shards cluster RED ES_SHARD_991"),
    ("ODBC_DRV_204", "Legacy LIS Windows bridge failing with IM002 Data source name not found after patch.", "Re-register 64-bit SQL Server ODBC DSN in System DSN and restart LIS service.", "LIS Windows bridge IM002 Data source name not found ODBC_DRV_204"),
    ("GRPC_DEAD_504", "Internal specimen-tracking gRPC call hitting DEADLINE_EXCEEDED after 3000ms.", "Add composite index on specimen_barcode and raise gRPC client timeout to 8s.", "specimen-tracking gRPC DEADLINE_EXCEEDED timeout GRPC_DEAD_504"),
    ("JWT_SKEW_409", "Mobile phlebotomy app login failing with TokenUsedBeforeIssued due to clock drift.", "Sync NTP chronyd daemon on auth-api pods and allow 30s leeway in JWT verifier.", "Mobile phlebotomy login TokenUsedBeforeIssued clock drift JWT_SKEW_409"),
    ("SFTP_DROP_612", "Nightly insurance EDI 837 batch upload dropped mid-transfer with SSH broken pipe.", "Enable ServerAliveInterval 30 in SFTP client and switch to atomic temp-file rename.", "Nightly EDI 837 SFTP upload broken pipe SFTP_DROP_612"),
    ("CORS_API_405", "Clinician React portal blocked by CORS preflight OPTIONS 405 on /api/v2/orders.", "Whitelist portal origin in FastAPI CORSMiddleware and allow OPTIONS method.", "React portal blocked CORS preflight OPTIONS 405 /api/v2/orders CORS_API_405"),
    ("PG_WAL_998", "Primary Postgres disk at 98% due to pg_wal accumulation from inactive replication slot.", "Drop orphaned replication slot replica_old_01 and run manual CHECKPOINT.", "Postgres disk 98% pg_wal inactive replication slot PG_WAL_998"),
    ("PDF_FONT_311", "Patient discharge summary PDF rendering garbled Malayalam/Unicode characters in WeasyPrint.", "Install Noto Sans Unicode fonts in Docker image and rebuild fontconfig cache.", "Discharge summary PDF garbled Unicode characters WeasyPrint PDF_FONT_311"),
    ("WEBHOOK_SIG_401", "Stripe/Razorpay billing webhook rejected with HMAC signature mismatch.", "Read raw request.body() bytes before JSON parsing when verifying webhook HMAC.", "Billing webhook rejected HMAC signature mismatch WEBHOOK_SIG_401"),
]

NOISE_SERVICES = [
    "patient-sync-api", "billing-worker", "ehr-gateway", "lab-ingestor",
    "pacs-bridge", "auth-service", "notification-dispatcher", "fhir-adapter",
    "specimen-tracker", "portal-backend", "lis-connector", "audit-logger"
]
NOISE_ERRORS = [
    ("500", "Internal server error while processing request payload on {svc} endpoint /api/v1/{ep}.", "Inspect stack trace in Kibana, patch null-pointer check in {svc}, and redeploy."),
    ("502", "Bad gateway returned by NGINX upstream for {svc} during peak clinic morning traffic.", "Increase gunicorn worker count on {svc} and tune proxy_read_timeout to 60s."),
    ("504", "Gateway timeout waiting for downstream response from {svc} on /api/v1/{ep}.", "Profile slow SQL query in {svc}, add missing index, and restart worker pool."),
    ("429", "Too many requests throttled by rate limiter on {svc} for partner integration.", "Implement token-bucket backoff in client and raise burst limit for verified partner."),
    ("408", "Client request timeout while streaming payload to {svc} over unstable clinic VPN.", "Enable chunked upload retries and increase keepalive timeout on {svc}."),
    ("DB_CONN", "Connection pool timeout acquiring slot from PostgreSQL in {svc} worker.", "Audit unclosed DB sessions in {svc} and verify PgBouncer transaction pooling."),
    ("MEM_WARN", "High RSS memory warning (>85%) triggered on {svc} container pod.", "Fix DataFrame memory leak in {svc} batch job and enforce garbage collection."),
    ("QUEUE_STALL", "Background job stalled in queue for {svc} after transient broker disconnect.", "Enable consumer heartbeat recovery and replay failed messages from DLQ."),
]
NOISE_ENDPOINTS = ["records", "appointments", "orders", "invoices", "results", "patients", "webhooks", "status"]


def build_synthetic_dataset(total_count: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(42)
    tickets = []
    golden_queries = []

    for err_code, desc, res, query in GOLDEN_NEEDLES:
        tickets.append({
            "error_code": err_code,
            "incident_description": desc,
            "resolution": res,
        })
        golden_queries.append({
            "query": query,
            "expected_error_code": err_code,
        })

    remaining = max(0, total_count - len(tickets))
    for i in range(remaining):
        svc = rng.choice(NOISE_SERVICES)
        ep = rng.choice(NOISE_ENDPOINTS)
        err_prefix, desc_tpl, res_tpl = rng.choice(NOISE_ERRORS)
        tickets.append({
            "error_code": f"{err_prefix}_{i % 50}",
            "incident_description": f"[Ticket #{i+1000}] " + desc_tpl.format(svc=svc, ep=ep),
            "resolution": res_tpl.format(svc=svc),
        })

    return tickets, golden_queries


def ingest(total_count: int, reset: bool, chunk_size: int = 500, batch_size: int = 32) -> None:
    torch.set_num_threads(4)
    init_db(reset=reset)

    print(f"Generating {total_count} synthetic Healthcare ITSM tickets...")
    tickets, golden_queries = build_synthetic_dataset(total_count)

    bench_dir = Path("benchmarks")
    bench_dir.mkdir(exist_ok=True)
    golden_path = bench_dir / "golden_queries.json"
    golden_path.write_text(json.dumps(golden_queries, indent=2), encoding="utf-8")
    print(f"Saved {len(golden_queries)} golden eval queries -> {golden_path}")

    print(f"Loading embedding model: {settings.embedding_model}...")
    embedder = SentenceTransformer(settings.embedding_model, device="cpu")

    print(f"Streaming ingestion: chunk_size={chunk_size}, batch_size={batch_size}...")
    for start in range(0, len(tickets), chunk_size):
        chunk = tickets[start : start + chunk_size]
        texts = [
            f"{t['error_code']} {t['incident_description']} {t['resolution']}"
            for t in chunk
        ]

        vectors = embedder.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        rows = [
            {
                "error_code": t["error_code"],
                "incident_description": t["incident_description"],
                "resolution": t["resolution"],
                "embedding": vec.tolist(),
            }
            for t, vec in zip(chunk, vectors)
        ]

        with engine.begin() as conn:
            conn.execute(insert(ITSMTicket), rows)

        done = min(start + chunk_size, len(tickets))
        print(f"  Inserted {done}/{len(tickets)} tickets...")

        del texts, vectors, rows
        gc.collect()

    with engine.connect() as conn:
        count = conn.execute(text("SELECT COUNT(*) FROM historical_tickets")).scalar_one()

    print(f"Done! PostgreSQL now has {count} rows (SYNTHETIC dataset).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest synthetic Healthcare ITSM tickets.")
    parser.add_argument("--count", type=int, default=10000, help="Total synthetic tickets to ingest")
    parser.add_argument("--reset", action="store_true", help="Drop and recreate table before ingesting")
    parser.add_argument("--chunk-size", type=int, default=500, help="Rows embedded & inserted per chunk")
    parser.add_argument("--batch-size", type=int, default=32, help="Model batch size (lower = less RAM)")
    args = parser.parse_args()
    ingest(
        total_count=args.count,
        reset=args.reset,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
    )