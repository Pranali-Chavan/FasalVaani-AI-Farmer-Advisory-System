
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

CHUNKS_FILE = (
    Path(__file__).resolve().parent.parent
    / "rag"
    / "clean_chunks.json"
)

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "evaluation"
)

PARTIAL_THRESHOLD = 0.35
ADEQUATE_THRESHOLD = 0.48
MIN_ADEQUATE_CHUNKS = 2

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 1. CONFIGURATION
# ==========================================
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Evaluate clean_chunks.json
CHUNKS_FILE = PROJECT_ROOT / "rag" / "clean_chunks.json"

# Save evaluation reports
OUTPUT_DIR = Path(__file__).resolve().parent / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. REQUIRED AGRICULTURAL KNOWLEDGE
# ==========================================

TOPICS = {
    "Varieties": {
        "Variety names": "Sugarcane variety names and recommended cultivars",
        "Characteristics": "Characteristics of sugarcane varieties, maturity, yield and disease resistance",
        "Yield potential": "Sugarcane yield potential and productivity",
        "Regional suitability": "Sugarcane variety suitability for different regions and climate"
    },

    "Planting": {
        "Planting seasons": "Recommended sugarcane planting seasons and timing",
        "Planting methods": "Sugarcane planting methods including trench and furrow planting",
        "Spacing": "Sugarcane row spacing and plant spacing",
        "Seed rate": "Sugarcane seed requirement, sett quantity and bud number"
    },

    "Fertilizer": {
        "NPK requirements": "Nitrogen phosphorus and potassium requirements of sugarcane",
        "Fertilizer dosage": "Recommended fertilizer quantities and dosage for sugarcane",
        "Application timing": "Fertilizer application timing and crop growth stages",
        "Application methods": "Methods of fertilizer application in sugarcane"
    },

    "Irrigation": {
        "Water requirements": "Water requirements of sugarcane crop",
        "Irrigation stages": "Critical growth stages requiring irrigation",
        "Scheduling": "Sugarcane irrigation scheduling, intervals and frequency",
        "Irrigation methods": "Furrow, drip and other irrigation methods"
    },

    "Pest management": {
        "Pest identification": "Identification of common sugarcane insect pests",
        "Symptoms": "Damage symptoms caused by sugarcane pests",
        "Prevention": "Preventive practices for sugarcane pest management",
        "Control methods": "Integrated pest management and pest control methods"
    },

    "Disease management": {
        "Disease identification": "Identification of sugarcane diseases",
        "Symptoms": "Symptoms of sugarcane diseases",
        "Causes": "Causes and pathogens responsible for sugarcane diseases",
        "Management": "Prevention and management of sugarcane diseases"
    },

    "Soil": {
        "Soil types": "Suitable soil types for sugarcane cultivation",
        "Soil pH": "Suitable soil pH for sugarcane cultivation",
        "Soil preparation": "Land preparation and soil preparation before planting",
        "Nutrient requirements": "Soil nutrients and nutrient management"
    },

    "Harvesting": {
        "Maturity indicators": "Sugarcane maturity indicators and maturity testing",
        "Harvesting time": "Sugarcane harvesting age and harvesting time",
        "Harvesting methods": "Sugarcane harvesting methods and cutting practices"
    },

    "Ratoon management": {
        "Ratoon selection": "Selection of suitable fields for ratoon sugarcane",
        "Ratoon management": "Ratoon crop management and intercultural operations",
        "Fertilizer and irrigation": "Fertilizer and irrigation practices for ratoon crops"
    },

    "Weed management": {
        "Weed identification": "Common weeds in sugarcane fields",
        "Prevention": "Preventive and cultural weed management practices",
        "Control methods": "Mechanical, manual and chemical weed control"
    }
}


# ==========================================
# 3. LOAD CHUNKS
# ==========================================

def load_chunks(file_path):

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Support common JSON structures
    if isinstance(data, dict):
        for key in ["chunks", "documents", "data", "records"]:
            if isinstance(data.get(key), list):
                data = data[key]
                break

    chunks = []

    if not isinstance(data, list):
        raise ValueError(
            "Unsupported chunks.json format. Expected a list of chunks."
        )

    for i, item in enumerate(data):

        if isinstance(item, str):
            text = item
            chunk_id = i

        elif isinstance(item, dict):

            text = None

            for key in [
                "text", "content", "chunk",
                "page_content", "document"
            ]:
                if isinstance(item.get(key), str):
                    text = item[key]
                    break

            chunk_id = item.get(
                "chunk_id",
                item.get("id", i)
            )

        else:
            continue

        if text and len(text.strip()) >= 30:
            chunks.append({
                "id": str(chunk_id),
                "text": text.strip()
            })

    # Remove exact duplicate text
    unique_chunks = []
    seen = set()

    for chunk in chunks:
        if chunk["text"] not in seen:
            seen.add(chunk["text"])
            unique_chunks.append(chunk)

    return unique_chunks


# ==========================================
# 4. LOAD EMBEDDING MODEL
# ==========================================

def load_model():

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded.")

    return model


# ==========================================
# 5. EVALUATE KNOWLEDGE COVERAGE
# ==========================================

def evaluate_coverage(chunks, model):

    chunk_texts = [
        chunk["text"] for chunk in chunks
    ]

    print("\nGenerating chunk embeddings...")

    chunk_embeddings = model.encode(
        chunk_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=32
    )

    results = []

    for topic, subtopics in TOPICS.items():

        for subtopic, description in subtopics.items():

            query = (
                topic + ". " +
                subtopic + ". " +
                description
            )

            query_embedding = model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True
            )[0]

            # Cosine similarity
            similarities = np.dot(
                chunk_embeddings,
                query_embedding
            )

            ranked_indices = np.argsort(
                similarities
            )[::-1]

            best_score = float(
                similarities[ranked_indices[0]]
            )

            adequate_matches = [
                idx for idx in ranked_indices
                if similarities[idx] >= ADEQUATE_THRESHOLD
            ]

            partial_matches = [
                idx for idx in ranked_indices
                if similarities[idx] >= PARTIAL_THRESHOLD
            ]

            # Assign preliminary coverage score
            if (
                best_score >= ADEQUATE_THRESHOLD
                and len(adequate_matches) >= MIN_ADEQUATE_CHUNKS
            ):
                score = 2
                status = "Adequate"

            elif best_score >= PARTIAL_THRESHOLD:
                score = 1
                status = "Partial"

            else:
                score = 0
                status = "Missing / Weak"

            # Store top evidence chunks
            evidence_indices = partial_matches[:3]

            evidence_ids = []
            evidence_text = []

            for idx in evidence_indices:

                evidence_ids.append(
                    chunks[idx]["id"]
                )

                evidence_text.append(
                    chunks[idx]["text"][:200]
                )

            results.append({
                "Topic": topic,
                "Subtopic": subtopic,
                "Score": score,
                "Status": status,
                "Best Similarity": round(best_score, 4),
                "Matching Chunks": len(partial_matches),
                "Evidence Chunk IDs": ", ".join(
                    evidence_ids
                ),
                "Evidence": " | ".join(
                    evidence_text
                )
            })

    return results


# ==========================================
# 6. GENERATE REPORT
# ==========================================

def generate_report(results):

    df = pd.DataFrame(results)

    total_subtopics = len(df)

    total_score = df["Score"].sum()

    maximum_score = total_subtopics * 2

    coverage = (
        total_score / maximum_score
    ) * 100

    # Topic-wise summary
    topic_summary = (
        df.groupby("Topic")
        .agg(
            Total_Subtopics=("Subtopic", "count"),
            Obtained_Score=("Score", "sum")
        )
        .reset_index()
    )

    topic_summary["Maximum_Score"] = (
        topic_summary["Total_Subtopics"] * 2
    )

    topic_summary["Coverage_Percentage"] = (
        topic_summary["Obtained_Score"] /
        topic_summary["Maximum_Score"]
    ) * 100

    topic_summary["Coverage_Percentage"] = (
        topic_summary["Coverage_Percentage"].round(2)
    )

    # Save reports
    df.to_csv(
        OUTPUT_DIR / "subtopic_coverage.csv",
        index=False,
        encoding="utf-8-sig"
    )

    topic_summary.to_csv(
        OUTPUT_DIR / "topic_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    df.to_json(
        OUTPUT_DIR / "coverage_report.json",
        orient="records",
        force_ascii=False,
        indent=4
    )

    # Print structured table
    print("\n" + "=" * 100)
    print("AGRIGPT KNOWLEDGE BASE SUBTOPIC EVALUATION")
    print("=" * 100)

    print(
        df[
            [
                "Topic",
                "Subtopic",
                "Score",
                "Status",
                "Best Similarity",
                "Matching Chunks"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 80)
    print("TOPIC-WISE COVERAGE")
    print("=" * 80)

    print(topic_summary.to_string(index=False))

    print("\n" + "=" * 60)
    print("FINAL KNOWLEDGE BASE COVERAGE")
    print("=" * 60)

    print(f"Total subtopics : {total_subtopics}")
    print(f"Total score     : {total_score}/{maximum_score}")
    print(f"Coverage        : {coverage:.2f}%")

    print("=" * 60)

    print("\nReports saved in:", OUTPUT_DIR.resolve())

    print("\nIMPORTANT:")
    print("Similarity-based scores are preliminary.")
    print("Manually verify evidence and agricultural correctness.")


# ==========================================
# 7. MAIN
# ==========================================

def main():

    if not CHUNKS_FILE.exists():
        print("ERROR: clean_chunks.json not found!")
        print("Expected path:", CHUNKS_FILE)
        return

    print("Loading AgriGPT agricultural knowledge base...")

    chunks = load_chunks(CHUNKS_FILE)

    if not chunks:

        print("No valid chunks found.")
        print("Check the JSON structure of chunks.json.")
        return

    print("Total unique chunks:", len(chunks))

    model = load_model()

    results = evaluate_coverage(
        chunks,
        model
    )

    generate_report(results)


if __name__ == "__main__":
    main()
