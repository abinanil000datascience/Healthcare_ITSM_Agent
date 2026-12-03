import json
import sys
from pathlib import Path

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextRecall, ResponseRelevancy
from sqlalchemy import create_engine, text
from config import settings
from services.rag_engine import ITSMRAGEngine
from services.retrieval import HybridRetriever

FAITHFULNESS_GATE = 0.75
engine = create_engine(settings.database_url)

def load_golden_eval_set(limit: int = 5) -> list[dict[str, str]]:
    """Fetch real seeded golden needle tickets directly from Postgres."""
    sql = text("""
        SELECT error_code, incident_description, resolution
        FROM historical_tickets
        ORDER BY id ASC
        LIMIT :limit
    """)
    with engine.connect() as conn:
        rows = conn.execute(sql, {"limit": limit}).mappings().all()

    if not rows:
        raise RuntimeError("No tickets found in historical_tickets table. Seed the DB first.")

    return [
        {
            "query": f"Error {r['error_code']}: {r['incident_description']}",
            "reference": r["resolution"],
        }
        for r in rows
    ]


def main() -> None:
    golden_eval_set = load_golden_eval_set(limit=5)
    retriever = HybridRetriever()
    rag_engine = ITSMRAGEngine()

    samples: list[SingleTurnSample] = []
    print(f"Running live RAG pipeline on {len(golden_eval_set)} golden queries from Postgres...")

    for item in golden_eval_set:
        tickets = retriever.search_and_rerank(
            item["query"],
            candidate_k=20,
            top_k=3,
            min_rerank_score=-10.0,
        )
        if not tickets:
            continue

        diagnosis, _ = rag_engine.generate_diagnosis(item["query"], tickets)
        answer_text = (
            f"Root cause: {diagnosis.root_cause}. Steps: "
            + "; ".join(diagnosis.resolution_steps)
        )
        contexts = [
            f"[{t.error_code}] {t.incident_description} Resolution: {t.resolution}"
            for t in tickets
        ]
        samples.append(
            SingleTurnSample(
                user_input=item["query"],
                response=answer_text,
                retrieved_contexts=contexts,
                reference=item["reference"],
            )
        )

    dataset = EvaluationDataset(samples=samples)
    judge_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
            temperature=0.0,
        )
    )
    judge_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name=settings.embedding_model)
    )

    print("Evaluating with RAGAS (Faithfulness, ResponseRelevancy, ContextRecall)...")
    result = evaluate(
        dataset=dataset,
        metrics=[Faithfulness(), ResponseRelevancy(), LLMContextRecall()],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )

    df = result.to_pandas()
    summary = {
        "samples_evaluated": len(samples),
        "faithfulness": round(float(df["faithfulness"].mean()), 4),
        "answer_relevancy": round(float(df["answer_relevancy"].mean()), 4),
        "context_recall": round(float(df["context_recall"].mean()), 4),
        "gate_threshold_faithfulness": FAITHFULNESS_GATE,
    }
    summary["gate_passed"] = summary["faithfulness"] >= FAITHFULNESS_GATE

    out_path = Path("benchmarks/ragas_results.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== RAGAS EVAL COMPLETE ===")
    print(json.dumps(summary, indent=2))

    if not summary["gate_passed"]:
        print(f"EVAL GATE FAILED: faithfulness {summary['faithfulness']} < {FAITHFULNESS_GATE}")
        sys.exit(1)


if __name__ == "__main__":
    main()