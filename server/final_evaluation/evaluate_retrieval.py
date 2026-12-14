
"""
AgriGPT Retrieval Evaluation
=============================

Reproduces the retrieval configuration in api/main.py.

Input:
    rag/chunks.json
    rag/faiss.index
    final evaluation/benchmark_output/verified_benchmark.json

Output:
    final evaluation/retrieval_evaluation_output/
        retrieval_results.json
        retrieval_results.csv
        evaluation_summary.json
"""

import json
import csv
import re
from pathlib import Path
from collections import Counter

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. CONFIGURATION - MATCHES api/main.py
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHUNKS_FILE = PROJECT_ROOT / "rag" / "chunks.json"
INDEX_FILE = PROJECT_ROOT / "rag" / "faiss.index"

BENCHMARK_DIR = (
    Path(__file__).resolve().parent
    / "benchmark_output"
)

BENCHMARK_FILE = (
    BENCHMARK_DIR / "verified_benchmark.json"
)

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "retrieval_evaluation_output"
)

OUTPUT_JSON = OUTPUT_DIR / "retrieval_results.json"
OUTPUT_CSV = OUTPUT_DIR / "retrieval_results.csv"
OUTPUT_SUMMARY = OUTPUT_DIR / "evaluation_summary.json"

EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

TOP_K = 5


# ============================================================
# 2. FILE LOADING
# ============================================================

def load_json(path):

    if not path.is_file():
        raise FileNotFoundError(
            f"File not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_data():

    print("\nLoading AgriGPT evaluation data...")

    chunks = load_json(CHUNKS_FILE)
    benchmark = load_json(BENCHMARK_FILE)

    if not isinstance(chunks, list):
        raise ValueError("chunks.json must contain a list.")

    if not isinstance(benchmark, list):
        raise ValueError(
            "verified_benchmark.json must contain a list."
        )

    index = faiss.read_index(str(INDEX_FILE))

    if index.ntotal != len(chunks):
        raise ValueError(
            f"FAISS contains {index.ntotal} vectors, "
            f"but chunks.json contains {len(chunks)} chunks."
        )

    print(f"Chunks: {len(chunks)}")
    print(f"Benchmark questions: {len(benchmark)}")
    print(f"FAISS vectors: {index.ntotal}")
    print(f"FAISS dimension: {index.d}")

    return chunks, benchmark, index


# ============================================================
# 3. EXACT QUERY TRANSFORMATION FROM api/main.py
# ============================================================

def build_retrieval_query(question: str) -> str:

    """
    Keep this function synchronized with api/main.py.
    """

    q = question.lower()
    hints = []

    mappings = {
        ("pani", "paani", "पाणी", "sinchan", "सिंचन", "irrigat"):
            "sugarcane irrigation water requirement irrigation scheduling",

        ("khat", "khata", "खत", "fertilizer", "fertiliser"):
            "sugarcane fertilizer nutrient management NPK application",

        ("usala", "usache", "usachi", "ऊस", "sugarcane"):
            "sugarcane crop cultivation",

        ("rog", "रोग", "disease"):
            "sugarcane disease management symptoms control",

        ("kida", "किड", "pest", "कीड"):
            "sugarcane pest management insect control",

        ("lavani", "लागवड", "planting", "setts"):
            "sugarcane planting methods seed setts spacing",

        ("kapani", "कापणी", "harvest", "todani"):
            "sugarcane harvesting maturity",

        ("tana", "तण", "weed", "तणनाशक"):
            "sugarcane weed management",

        ("khodva", "खोडवा", "ratoon"):
            "sugarcane ratoon crop management",
    }

    for terms, hint in mappings.items():

        if any(term in q for term in terms):
            hints.append(hint)

    if not hints:
        return question

    return (
        question
        + "\nAgricultural retrieval keywords: "
        + "; ".join(dict.fromkeys(hints))
    )


# ============================================================
# 4. LOAD EMBEDDING MODEL
# ============================================================

def load_embedding_model(index):

    print("\nLoading embedding model...")

    model = SentenceTransformer(EMBEDDING_MODEL)

    dimension = model.get_embedding_dimension()

    if dimension != index.d:
        raise ValueError(
            f"Embedding dimension mismatch. "
            f"Model: {dimension}, FAISS: {index.d}"
        )

    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Embedding dimension: {dimension}")

    return model


# ============================================================
# 5. RETRIEVE TOP-K CHUNKS
# ============================================================

def retrieve_top_k(question, model, index, chunks):

    # Same transformation used by the production backend.
    retrieval_query = build_retrieval_query(question)

    # Same normalization and NumPy conversion.
    vector = model.encode(
        [retrieval_query],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    vector = np.asarray(
        vector,
        dtype=np.float32
    )

    if vector.shape[1] != index.d:
        raise ValueError(
            "Query vector dimension does not match FAISS."
        )

    scores, indices = index.search(
        vector,
        min(TOP_K, index.ntotal)
    )

    results = []

    for rank, (score, chunk_index) in enumerate(
        zip(scores[0], indices[0]),
        start=1
    ):

        chunk_index = int(chunk_index)

        if chunk_index < 0 or chunk_index >= len(chunks):
            continue

        chunk = chunks[chunk_index]

        if not isinstance(chunk, dict):
            continue

        results.append({

            "rank": rank,

            "chunk_index": chunk_index,

            "faiss_score": float(score),

            "topic": chunk.get("topic", "unknown"),

            "source": chunk.get("source", "unknown"),

            "text": str(
                chunk.get("text", "")
            )

        })

    return retrieval_query, results


# ============================================================
# 6. READ RELEVANCE GROUND TRUTH
# ============================================================

def get_ground_truth(question):

    relevant_indices = set(
        int(index)
        for index in question.get(
            "relevant_chunk_indices",
            []
        )
    )

    graded_relevance = {}

    for item in question.get(
        "automatic_relevance_judgments",
        []
    ):

        index = int(item["chunk_index"])
        score = int(item["score"])

        graded_relevance[index] = score

    # Check consistency with the verified benchmark.
    expected_relevant = {
        index
        for index, score in graded_relevance.items()
        if score >= 2
    }

    if relevant_indices != expected_relevant:
        raise ValueError(
            f"Ground-truth mismatch for {question.get('id')}. "
            "Check verified_benchmark.json."
        )

    return relevant_indices, graded_relevance


# ============================================================
# 7. METRICS
# ============================================================

def calculate_precision(retrieved, relevant, k):

    if k == 0:
        return 0.0

    relevant_retrieved = sum(
        1 for index in retrieved[:k]
        if index in relevant
    )

    return relevant_retrieved / k


def calculate_recall(retrieved, relevant, k):

    if not relevant:
        return 0.0

    relevant_retrieved = sum(
        1 for index in retrieved[:k]
        if index in relevant
    )

    return relevant_retrieved / len(relevant)


def calculate_mrr(retrieved, relevant, k):

    for rank, index in enumerate(
        retrieved[:k],
        start=1
    ):

        if index in relevant:
            return 1.0 / rank

    return 0.0


def calculate_dcg(relevance_scores):

    total = 0.0

    for rank, score in enumerate(
        relevance_scores,
        start=1
    ):

        gain = (2 ** score) - 1

        discount = np.log2(rank + 1)

        total += gain / discount

    return total


def calculate_ndcg(
    retrieved,
    graded_relevance,
    k
):

    actual_scores = [
        graded_relevance.get(index, 0)
        for index in retrieved[:k]
    ]

    ideal_scores = sorted(
        graded_relevance.values(),
        reverse=True
    )[:k]

    if not ideal_scores:
        return 0.0

    dcg = calculate_dcg(actual_scores)

    idcg = calculate_dcg(ideal_scores)

    if idcg == 0:
        return 0.0

    return dcg / idcg


# ============================================================
# 8. EVALUATE ONE QUESTION
# ============================================================

def evaluate_question(
    question,
    model,
    index,
    chunks
):

    qid = question["id"]

    query = question["query"]

    relevant, graded = get_ground_truth(
        question
    )

    transformed_query, retrieved_results = retrieve_top_k(
        query,
        model,
        index,
        chunks
    )

    retrieved_ids = [
        item["chunk_index"]
        for item in retrieved_results
    ]

    unjudged_ids = [
        chunk_id
        for chunk_id in retrieved_ids
        if chunk_id not in graded
    ]

    precision = calculate_precision(
        retrieved_ids,
        relevant,
        TOP_K
    )

    recall = calculate_recall(
        retrieved_ids,
        relevant,
        TOP_K
    )

    mrr = calculate_mrr(
        retrieved_ids,
        relevant,
        TOP_K
    )

    ndcg = calculate_ndcg(
        retrieved_ids,
        graded,
        TOP_K
    )

    return {

        "question_id": qid,

        "query": query,

        "retrieval_query": transformed_query,

        "topic": question.get("topic", "unknown"),

        "language": question.get("language", "unknown"),

        "ground_truth_relevant_ids": sorted(relevant),

        "total_relevant_chunks": len(relevant),

        "retrieved_chunk_ids": retrieved_ids,

        "retrieved_results": retrieved_results,

        "unjudged_retrieved_chunk_ids": unjudged_ids,

        "metrics": {

            "precision_at_5": precision,

            "recall_at_5": recall,

            "mrr_at_5": mrr,

            "ndcg_at_5": ndcg

        }

    }


# ============================================================
# 9. EVALUATE ALL QUESTIONS
# ============================================================

def evaluate_all(
    benchmark,
    model,
    index,
    chunks
):

    results = []

    total = len(benchmark)

    for position, question in enumerate(
        benchmark,
        start=1
    ):

        print(
            f"[{position}/{total}] "
            f"Evaluating {question['id']}..."
        )

        result = evaluate_question(
            question,
            model,
            index,
            chunks
        )

        results.append(result)

        metrics = result["metrics"]

        print(
            f"  Recall={metrics['recall_at_5']:.3f} | "
            f"Precision={metrics['precision_at_5']:.3f} | "
            f"MRR={metrics['mrr_at_5']:.3f} | "
            f"nDCG={metrics['ndcg_at_5']:.3f}"
        )

        if result["unjudged_retrieved_chunk_ids"]:

            print(
                "  WARNING: Unjudged retrieved chunks:",
                result["unjudged_retrieved_chunk_ids"]
            )

    return results


# ============================================================
# 10. CALCULATE OVERALL METRICS
# ============================================================

def calculate_summary(results):

    count = len(results)

    if count == 0:
        raise ValueError("No evaluation results.")

    metric_names = [
        "precision_at_5",
        "recall_at_5",
        "mrr_at_5",
        "ndcg_at_5"
    ]

    averages = {}

    for name in metric_names:

        values = [
            item["metrics"][name]
            for item in results
        ]

        averages[name] = float(
            np.mean(values)
        )

    topic_scores = {}

    topics = sorted(
        set(item["topic"] for item in results)
    )

    for topic in topics:

        topic_results = [
            item for item in results
            if item["topic"] == topic
        ]

        topic_scores[topic] = {

            "question_count": len(topic_results),

            "recall_at_5": float(
                np.mean([
                    x["metrics"]["recall_at_5"]
                    for x in topic_results
                ])
            ),

            "precision_at_5": float(
                np.mean([
                    x["metrics"]["precision_at_5"]
                    for x in topic_results
                ])
            ),

            "mrr_at_5": float(
                np.mean([
                    x["metrics"]["mrr_at_5"]
                    for x in topic_results
                ])
            ),

            "ndcg_at_5": float(
                np.mean([
                    x["metrics"]["ndcg_at_5"]
                    for x in topic_results
                ])
            )

        }

    unjudged_count = sum(
        len(item["unjudged_retrieved_chunk_ids"])
        for item in results
    )

    return {

        "total_questions": count,

        "top_k": TOP_K,

        "embedding_model": EMBEDDING_MODEL,

        "average_metrics": averages,

        "topic_wise_metrics": topic_scores,

        "questions_with_unjudged_results": sum(
            bool(item["unjudged_retrieved_chunk_ids"])
            for item in results
        ),

        "total_unjudged_retrieved_chunks": unjudged_count,

        "ground_truth_note": (
            "Metrics are provisional because relevance labels "
            "cover only the judged candidate pool. Unjudged "
            "retrieved chunks are not confirmed irrelevant."
        )

    }


# ============================================================
# 11. EXPORT RESULTS
# ============================================================

def export_results(results, summary):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2
        )

    fields = [
        "question_id",
        "topic",
        "language",
        "query",
        "ground_truth_relevant_ids",
        "retrieved_chunk_ids",
        "precision_at_5",
        "recall_at_5",
        "mrr_at_5",
        "ndcg_at_5",
        "unjudged_retrieved_chunk_ids"
    ]

    with open(
        OUTPUT_CSV,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for item in results:

            writer.writerow({

                "question_id": item["question_id"],

                "topic": item["topic"],

                "language": item["language"],

                "query": item["query"],

                "ground_truth_relevant_ids": json.dumps(
                    item["ground_truth_relevant_ids"]
                ),

                "retrieved_chunk_ids": json.dumps(
                    item["retrieved_chunk_ids"]
                ),

                "precision_at_5": item["metrics"]["precision_at_5"],

                "recall_at_5": item["metrics"]["recall_at_5"],

                "mrr_at_5": item["metrics"]["mrr_at_5"],

                "ndcg_at_5": item["metrics"]["ndcg_at_5"],

                "unjudged_retrieved_chunk_ids": json.dumps(
                    item["unjudged_retrieved_chunk_ids"]
                )

            })

    with open(
        OUTPUT_SUMMARY,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2
        )


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print("=" * 65)
    print("AgriGPT Retrieval Performance Evaluation")
    print("=" * 65)

    chunks, benchmark, index = load_data()

    model = load_embedding_model(index)

    results = evaluate_all(
        benchmark,
        model,
        index,
        chunks
    )

    summary = calculate_summary(
        results
    )

    export_results(
        results,
        summary
    )

    print("\n" + "=" * 65)
    print("RETRIEVAL EVALUATION COMPLETED")
    print("=" * 65)

    print(
        f"Questions evaluated: {summary['total_questions']}"
    )

    print("\nOVERALL METRICS")

    for name, value in summary["average_metrics"].items():

        print(
            f"{name}: {value:.4f} "
            f"({value * 100:.2f}%)"
        )

    print(
        "\nQuestions with unjudged retrieved chunks:",
        summary["questions_with_unjudged_results"]
    )

    print("\nOUTPUT FILES:")

    print(OUTPUT_JSON)
    print(OUTPUT_CSV)
    print(OUTPUT_SUMMARY)

    print("\nNOTE:")
    print(summary["ground_truth_note"])


if __name__ == "__main__":
    main()
