
"""
AgriGPT Hybrid Retrieval Benchmark Generator
==============================================

Generates 100 farmer-style benchmark questions using Groq.

Uses:
- Existing rag/chunks.json
- Existing rag/faiss.index
- Existing AgriGPT embedding model
- FAISS top-5 retrieval

Outputs:
- benchmark_output/retrieval_benchmark.json
- benchmark_output/benchmark_review.csv
- benchmark_output/generation_summary.json

IMPORTANT:
FAISS index positions correspond directly to the original
zero-based positions in chunks.json.

This script does not modify either RAG file.
"""

import csv
import json
import os
import random
import re
import time
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import faiss
from groq import Groq
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAG_DIR = PROJECT_ROOT / "rag"

CHUNKS_FILE = RAG_DIR / "chunks.json"
INDEX_FILE = RAG_DIR / "faiss.index"

OUTPUT_DIR = Path(__file__).resolve().parent / "benchmark_output"

OUTPUT_JSON = OUTPUT_DIR / "retrieval_benchmark.json"
OUTPUT_CSV = OUTPUT_DIR / "benchmark_review.csv"
OUTPUT_SUMMARY = OUTPUT_DIR / "generation_summary.json"

EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

# Change this through the GROQ_MODEL environment variable
GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

TOTAL_QUESTIONS = 100
TOP_K = 5
BATCH_SIZE = 5
MAX_CHUNK_CHARS = 3500

RANDOM_SEED = 42

# Balanced bilingual benchmark.
LANGUAGES = ["Marathi", "English"]


# ============================================================
# 2. TOPIC DEFINITIONS
# ============================================================

TOPIC_KEYWORDS = {

    "variety": [
        "variety", "varieties", "cultivar",
        "cane variety", "Co-",
        "जात", "वाण", "प्रकार"
    ],

    "planting": [
        "planting", "setts", "seed cane",
        "spacing", "furrow",
        "लागवड", "बेणे", "सरी", "अंतर"
    ],

    "fertilizer": [
        "fertilizer", "fertiliser", "urea",
        "nitrogen", "phosphorus", "potash",
        "nutrient", "manure",
        "खत", "युरिया", "नत्र", "स्फुरद"
    ],

    "irrigation": [
        "irrigation", "water management",
        "drip", "watering", "moisture",
        "पाणी", "सिंचन", "ठिबक", "ओलावा"
    ],

    "pest_management": [
        "pest", "insect", "borer",
        "termite", "white grub",
        "खोडकिड", "अळी", "कीड", "वाळवी"
    ],

    "disease_management": [
        "disease", "red rot", "smut",
        "wilt", "rust", "fungal",
        "रोग", "तांबेरा", "मर", "काणी"
    ],

    "soil": [
        "soil", "soil type", "soil test",
        "salinity", "alkaline", "pH",
        "माती", "जमीन", "क्षार", "सामू"
    ],

    "harvesting": [
        "harvest", "harvesting",
        "maturity", "cane cutting",
        "तोडणी", "काढणी", "परिपक्व"
    ],

    "ratoon": [
        "ratoon", "stubble",
        "ratoon management",
        "खोडवा", "खोडव्याचे"
    ],

    "weed_management": [
        "weed", "weeding", "herbicide",
        "weed control",
        "तण", "तणनाशक", "निंदणी"
    ]
}


# ============================================================
# 3. LOAD CHUNKS
# ============================================================

def get_chunk_text(chunk):

    if isinstance(chunk, dict):

        text = chunk.get("text", "")

        if isinstance(text, str):
            return text.strip()

    elif isinstance(chunk, str):

        return chunk.strip()

    return ""


def infer_topic(chunk):

    if isinstance(chunk, dict):

        for key in ["topic", "category", "subject", "section"]:

            value = str(chunk.get(key, "")).lower().strip()

            if value in TOPIC_KEYWORDS:
                return value

    text = get_chunk_text(chunk).lower()

    scores = {}

    for topic, keywords in TOPIC_KEYWORDS.items():

        scores[topic] = sum(
            1 for keyword in keywords
            if keyword.lower() in text
        )

    best_topic = max(scores, key=scores.get)

    if scores[best_topic] == 0:
        return "other"

    return best_topic


def load_chunks():

    if not CHUNKS_FILE.exists():

        raise FileNotFoundError(
            f"chunks.json not found: {CHUNKS_FILE}"
        )

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:

        chunks = json.load(file)

    if not isinstance(chunks, list):

        raise ValueError(
            "chunks.json must contain a JSON list."
        )

    valid_chunks = sum(
        bool(get_chunk_text(chunk))
        for chunk in chunks
    )

    if valid_chunks < TOTAL_QUESTIONS:

        raise ValueError(
            f"Only {valid_chunks} usable chunks found. "
            "100 source chunks are required."
        )

    print(f"Loaded chunks: {len(chunks)}")

    return chunks


# ============================================================
# 4. SELECT SOURCE CHUNKS
# ============================================================

def select_source_chunks(chunks):

    random.seed(RANDOM_SEED)

    topic_buckets = defaultdict(list)

    usable_indices = []

    for index, chunk in enumerate(chunks):

        if not get_chunk_text(chunk):
            continue

        usable_indices.append(index)

        topic = infer_topic(chunk)

        if topic in TOPIC_KEYWORDS:

            topic_buckets[topic].append(index)

    selected = []

    used_indices = set()

    # Aim for ten chunks from each of the ten topics.

    for topic in TOPIC_KEYWORDS:

        candidates = topic_buckets[topic][:]

        random.shuffle(candidates)

        for index in candidates[:10]:

            selected.append({
                "source_chunk_index": index,
                "topic": topic
            })

            used_indices.add(index)

    # Fill missing topic slots using other chunks.

    remaining = [
        index for index in usable_indices
        if index not in used_indices
    ]

    random.shuffle(remaining)

    for index in remaining:

        if len(selected) >= TOTAL_QUESTIONS:
            break

        topic = infer_topic(chunks[index])

        if topic not in TOPIC_KEYWORDS:
            topic = "other"

        selected.append({
            "source_chunk_index": index,
            "topic": topic
        })

        used_indices.add(index)

    if len(selected) < TOTAL_QUESTIONS:

        raise ValueError(
            f"Could select only {len(selected)} source chunks."
        )

    return selected[:TOTAL_QUESTIONS]


# ============================================================
# 5. INITIALIZE GROQ
# ============================================================

def initialize_groq():

    api_key = os.getenv("GROQ_API_KEY", "").strip()

    if not api_key:

        raise ValueError(
            "GROQ_API_KEY is not set.\n"
            'PowerShell: $env:GROQ_API_KEY="YOUR_API_KEY"'
        )

    return Groq(api_key=api_key)


# ============================================================
# 6. GENERATE QUESTIONS USING GROQ
# ============================================================

def parse_json_response(content):

    content = content.strip()

    content = re.sub(
        r"^```(?:json)?\s*",
        "",
        content,
        flags=re.IGNORECASE
    )

    content = re.sub(r"\s*```$", "", content)

    start = content.find("{")
    end = content.rfind("}")

    if start == -1 or end <= start:

        raise ValueError(
            "Groq did not return a valid JSON object."
        )

    return json.loads(content[start:end + 1])


def generate_batch(
    client,
    batch,
    chunks,
    batch_number
):

    passages = []

    for item in batch:

        index = item["source_chunk_index"]

        position = item["benchmark_position"]

        language = LANGUAGES[
            position % len(LANGUAGES)
        ]

        passages.append({

            "source_chunk_index": index,

            "topic": item["topic"],

            "language": language,

            "passage": get_chunk_text(
                chunks[index]
            )[:MAX_CHUNK_CHARS]

        })

    prompt = f"""
Generate exactly {len(passages)} farmer-style
retrieval benchmark questions.

Rules:

1. Generate one question for each passage.
2. Questions must be answerable from the given passage.
3. Do not invent facts, quantities, fertilizer doses,
   pesticide doses, or agricultural recommendations.
4. Do not provide answers.
5. Preserve source_chunk_index exactly.
6. Use natural farmer language.
7. Follow the requested language:
   Marathi = natural Marathi in Devanagari.
   English = natural English.
8. Avoid generic textbook questions.

Return valid JSON only:

{{
  "questions": [
    {{
      "source_chunk_index": 10,
      "topic": "irrigation",
      "language": "Marathi",
      "question": "ऊस पिकाला पाणी किती वेळा द्यावे?"
    }}
  ]
}}

PASSAGES:

{json.dumps(passages, ensure_ascii=False)}
"""

    allowed_indices = {
        item["source_chunk_index"]
        for item in batch
    }

    last_error = None

    for attempt in range(1, 4):

        try:

            response = client.chat.completions.create(

                model=GROQ_MODEL,

                messages=[

                    {
                        "role": "system",
                        "content": (
                            "You generate grounded agricultural "
                            "retrieval benchmark questions. "
                            "Return valid JSON only."
                        )
                    },

                    {
                        "role": "user",
                        "content": prompt
                    }

                ],

                temperature=0.3,

                max_completion_tokens=2200,

                response_format={
                    "type": "json_object"
                }

            )

            content = (
                response.choices[0].message.content
                or ""
            )

            parsed = parse_json_response(content)

            rows = parsed.get("questions", [])

            if not isinstance(rows, list):

                raise ValueError(
                    "'questions' must be a JSON list."
                )

            generated_by_index = {}

            for row in rows:

                if not isinstance(row, dict):
                    continue

                try:

                    index = int(
                        row.get("source_chunk_index")
                    )

                except (TypeError, ValueError):

                    continue

                question = str(
                    row.get("question", "")
                ).strip()

                if index in allowed_indices and question:

                    generated_by_index[index] = question

            missing = (
                allowed_indices
                - set(generated_by_index)
            )

            if missing:

                raise ValueError(
                    f"Missing questions for chunk indices: "
                    f"{sorted(missing)}"
                )

            results = []

            for item in batch:

                index = item["source_chunk_index"]

                position = item["benchmark_position"]

                results.append({

                    "source_chunk_index": index,

                    "topic": item["topic"],

                    "language": LANGUAGES[
                        position % len(LANGUAGES)
                    ],

                    "query": generated_by_index[index]

                })

            return results

        except Exception as error:

            last_error = error

            print(
                f"Batch {batch_number}: "
                f"attempt {attempt}/3 failed: {error}"
            )

            if attempt < 3:

                time.sleep(
                    min(2 ** attempt, 8)
                )

    raise RuntimeError(
        f"Batch {batch_number} failed: {last_error}"
    )


# ============================================================
# 7. LOAD FAISS AND EMBEDDING MODEL
# ============================================================

def load_retrieval_components(chunks):

    if not INDEX_FILE.exists():

        raise FileNotFoundError(
            f"FAISS index not found: {INDEX_FILE}"
        )

    print("\nLoading FAISS index...")

    index = faiss.read_index(
        str(INDEX_FILE)
    )

    # Critical: the original FAISS index position must
    # correspond to the same position in chunks.json.

    if index.ntotal != len(chunks):

        raise ValueError(
            "\nFAISS/chunks.json alignment failed!\n"
            f"FAISS vectors: {index.ntotal}\n"
            f"JSON chunks: {len(chunks)}\n"
            "Use the matching index and chunks.json files."
        )

    print("FAISS/chunks.json alignment: PASS")

    print("\nLoading embedding model...")

    model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    if model.get_embedding_dimension() != index.d:

        raise ValueError(
            "Embedding dimension does not match FAISS index."
        )

    return index, model


# ============================================================
# 8. FAISS RETRIEVAL FOR GENERATED QUESTIONS
# ============================================================

def retrieve_candidates(
    questions,
    index,
    model
):

    query_texts = [
        item["query"]
        for item in questions
    ]

    vectors = model.encode(

        query_texts,

        normalize_embeddings=True,

        convert_to_numpy=True

    )

    vectors = np.asarray(
        vectors,
        dtype=np.float32
    )

    scores, indices = index.search(
        vectors,
        TOP_K
    )

    results = []

    for row_number, question in enumerate(questions):

        top_results = []

        for rank, (score, chunk_index) in enumerate(

            zip(
                scores[row_number],
                indices[row_number]
            ),

            start=1

        ):

            chunk_index = int(chunk_index)

            if chunk_index < 0:
                continue

            top_results.append({

                "rank": rank,

                "chunk_index": chunk_index,

                "faiss_score": float(score)

            })

        # Include original source chunk as a candidate,
        # even when it is not returned in FAISS top-5.

        candidate_indices = []

        for candidate in (

            [question["source_chunk_index"]]

            + [
                item["chunk_index"]
                for item in top_results
            ]

        ):

            if candidate not in candidate_indices:

                candidate_indices.append(candidate)

        results.append({

            "id": f"Q{row_number + 1:03d}",

            "topic": question["topic"],

            "language": question["language"],

            "query": question["query"],

            "source_chunk_index": (
                question["source_chunk_index"]
            ),

            "faiss_top_5": top_results,

            "candidate_relevant_chunk_indices": (
                candidate_indices
            ),

            # Leave ground-truth labels empty until
            # a human checks the actual chunk text.

            "relevant_chunk_indices": [],

            "relevance_verified": False

        })

    return results


# ============================================================
# 9. EXPORT JSON AND CSV
# ============================================================

def save_outputs(questions, chunks):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # JSON benchmark

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            questions,
            file,
            ensure_ascii=False,
            indent=2
        )

    # CSV for manual relevance review

    fields = [

        "id",
        "topic",
        "language",
        "query",
        "source_chunk_index",
        "faiss_top_5_indices",
        "candidate_relevant_chunk_indices",
        "source_chunk_preview",
        "candidate_chunk_previews",
        "relevant_chunk_indices_to_fill",
        "relevance_verified"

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

        for question in questions:

            source_index = (
                question["source_chunk_index"]
            )

            previews = []

            for index in (
                question[
                    "candidate_relevant_chunk_indices"
                ]
            ):

                preview = get_chunk_text(
                    chunks[index]
                )[:350].replace("\n", " ")

                previews.append(
                    f"INDEX {index}: {preview}"
                )

            writer.writerow({

                "id": question["id"],

                "topic": question["topic"],

                "language": question["language"],

                "query": question["query"],

                "source_chunk_index": source_index,

                "faiss_top_5_indices": ";".join(

                    str(item["chunk_index"])

                    for item in question["faiss_top_5"]

                ),

                "candidate_relevant_chunk_indices": ";".join(

                    str(index)

                    for index in question[
                        "candidate_relevant_chunk_indices"
                    ]

                ),

                "source_chunk_preview": (
                    get_chunk_text(
                        chunks[source_index]
                    )[:700].replace("\n", " ")
                ),

                "candidate_chunk_previews": (
                    " || ".join(previews)
                ),

                "relevant_chunk_indices_to_fill": "",

                "relevance_verified": "NO"

            })

    # Summary

    summary = {

        "total_questions": len(questions),

        "topic_distribution": dict(
            Counter(q["topic"] for q in questions)
        ),

        "language_distribution": dict(
            Counter(q["language"] for q in questions)
        ),

        "embedding_model": EMBEDDING_MODEL,

        "groq_model": GROQ_MODEL,

        "top_k": TOP_K,

        "faiss_chunk_alignment": "PASS",

        "relevance_labels_verified": False

    }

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
# 10. MAIN
# ============================================================

def main():

    print("=" * 65)

    print("AgriGPT Hybrid Retrieval Benchmark Generator")

    print("=" * 65)

    print(f"Project root: {PROJECT_ROOT}")

    print(f"Chunks file: {CHUNKS_FILE}")

    print(f"FAISS file: {INDEX_FILE}")

    print(f"Groq model: {GROQ_MODEL}")

    # Step 1: Load chunks

    chunks = load_chunks()

    # Step 2: Select 100 source chunks

    selected = select_source_chunks(chunks)

    print(
        f"\nSelected {len(selected)} source chunks."
    )

    print("\nSelected topic distribution:")

    for topic, count in sorted(
        Counter(
            item["topic"]
            for item in selected
        ).items()
    ):

        print(f"{topic:22s}: {count}")

    # Step 3: Initialize Groq

    client = initialize_groq()

    # Step 4: Split into batches

    batches = []

    for start in range(
        0,
        len(selected),
        BATCH_SIZE
    ):

        batch = selected[
            start:start + BATCH_SIZE
        ]

        for item in batch:

            item["benchmark_position"] = (
                selected.index(item)
            )

        batches.append(batch)

    # Step 5: Generate questions

    generated = []

    print(
        f"\nGenerating {TOTAL_QUESTIONS} questions..."
    )

    for batch_number, batch in enumerate(
        batches,
        start=1
    ):

        batch_questions = generate_batch(

            client,

            batch,

            chunks,

            batch_number

        )

        generated.extend(batch_questions)

        print(
            f"Batch {batch_number}/{len(batches)} "
            f"completed: {len(generated)}/{TOTAL_QUESTIONS}"
        )

    # Step 6: Detect duplicates

    normalized = [

        re.sub(
            r"\W+",
            "",
            item["query"].lower()
        )

        for item in generated

    ]

    duplicates = (
        len(normalized)
        - len(set(normalized))
    )

    if duplicates:

        print(
            f"\nWARNING: {duplicates} duplicate questions detected."
        )

    # Step 7: Load matching FAISS index/model

    index, model = load_retrieval_components(
        chunks
    )

    # Step 8: Retrieve candidate chunks

    print(
        "\nRunning FAISS top-5 retrieval..."
    )

    benchmark = retrieve_candidates(

        generated,

        index,

        model

    )

    # Step 9: Export

    save_outputs(
        benchmark,
        chunks
    )

    print("\n" + "=" * 65)

    print("BENCHMARK GENERATION COMPLETED")

    print("=" * 65)

    print(f"Questions: {len(benchmark)}")

    print(f"\nJSON: {OUTPUT_JSON}")

    print(f"CSV: {OUTPUT_CSV}")

    print(f"Summary: {OUTPUT_SUMMARY}")

    print("\nNEXT STEPS:")

    print("1. Open benchmark_review.csv in Excel.")

    print("2. Check each question and candidate chunk preview.")

    print("3. Fill relevant_chunk_indices_to_fill with the")
    print("   genuinely relevant zero-based chunk indices.")

    print("4. Mark relevance_verified as YES after checking.")

    print("5. Transfer verified indices to relevant_chunk_indices")
    print("   in retrieval_benchmark.json.")

    print("\nDo not reorder chunks.json or modify the FAISS index.")


if __name__ == "__main__":

    main()
