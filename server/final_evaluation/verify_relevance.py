
"""
AgriGPT Automatic Relevance Verification
==========================================

Groq model: openai/gpt-oss-120b

INPUT:
    rag/chunks.json
    final evaluation/benchmark_output/retrieval_benchmark.json

OUTPUT:
    benchmark_output/verified_benchmark.json
    benchmark_output/relevance_details.csv
    benchmark_output/relevance_summary.json
    benchmark_output/relevance_checkpoint.json

Scores:
    0 = Irrelevant
    1 = Related but does not answer
    2 = Partially answers
    3 = Directly answers

Scores 2 and 3 are initially considered relevant.
Score 2 is flagged for human review.

Original input files are never modified.
"""

import os
import json
import csv
import re
import time
from pathlib import Path
from collections import Counter


# ============================================================
# 1. CONFIGURATION
# ============================================================

from groq import Groq


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHUNKS_FILE = PROJECT_ROOT / "rag" / "chunks.json"

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "benchmark_output"
)

BENCHMARK_FILE = (
    OUTPUT_DIR / "retrieval_benchmark.json"
)

OUTPUT_JSON = (
    OUTPUT_DIR / "verified_benchmark.json"
)

OUTPUT_CSV = (
    OUTPUT_DIR / "relevance_details.csv"
)

OUTPUT_SUMMARY = (
    OUTPUT_DIR / "relevance_summary.json"
)

CHECKPOINT_FILE = (
    OUTPUT_DIR / "relevance_checkpoint.json"
)

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

MAX_CHUNK_CHARS = 700

MAX_RETRIES = 4

RELEVANT_THRESHOLD = 2

# Delay between successful question requests.
REQUEST_DELAY = 12

# Smaller output allowance to control token usage.
MAX_COMPLETION_TOKENS = 2048


# ============================================================
# 2. LOAD JSON FILES
# ============================================================

def load_json(path):

    if not path.exists():

        raise FileNotFoundError(
            f"File not found: {path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def get_chunk_text(chunk):

    if isinstance(chunk, dict):

        return str(
            chunk.get("text", "")
        ).strip()

    if isinstance(chunk, str):

        return chunk.strip()

    return ""


def load_data():

    print("\nLoading AgriGPT data...")

    chunks = load_json(CHUNKS_FILE)

    benchmark = load_json(BENCHMARK_FILE)

    if not isinstance(chunks, list):

        raise ValueError(
            "chunks.json must contain a list."
        )

    if not isinstance(benchmark, list):

        raise ValueError(
            "retrieval_benchmark.json must contain a list."
        )

    print(f"Total chunks: {len(chunks)}")

    print(f"Total questions: {len(benchmark)}")

    return chunks, benchmark


# ============================================================
# 3. PREPARE CANDIDATE CHUNKS
# ============================================================


def get_candidates(question, chunks):

    indices = []

    source_index = question.get(
        "source_chunk_index"
    )

    if source_index is not None:

        indices.append(int(source_index))

    for index in question.get(
        "candidate_relevant_chunk_indices",
        []
    ):

        indices.append(int(index))

    for item in question.get(
        "faiss_top_5",
        []
    ):

        if isinstance(item, dict):

            indices.append(
                int(item["chunk_index"])
            )

    indices = list(dict.fromkeys(indices))

    candidates = []

    for index in indices:

        if index < 0 or index >= len(chunks):

            raise IndexError(
                f"Invalid chunk index {index} "
                f"for question {question.get('id')}"
            )

        text = get_chunk_text(chunks[index])

        if not text:
            continue

        candidates.append({

            "chunk_index": index,

            "text": text[:MAX_CHUNK_CHARS]

        })

    return candidates


# ============================================================
# 4. GROQ INITIALIZATION
# ============================================================

def initialize_groq():

    api_key = os.getenv(
        "GROQ_API_KEY",
        ""
    ).strip()

    if not api_key:

        raise ValueError(
            "GROQ_API_KEY is missing.\n"
            'PowerShell: $env:GROQ_API_KEY="YOUR_API_KEY"'
        )

    print(f"\nGroq model: {GROQ_MODEL}")

    return Groq(api_key=api_key)


# ============================================================
# 5. JSON RESPONSE PARSER
# ============================================================

def parse_json_response(content):

    content = content.strip()

    content = re.sub(
        r"^```(?:json)?\s*",
        "",
        content,
        flags=re.IGNORECASE
    )

    content = re.sub(
        r"\s*```$",
        "",
        content
    )

    start = content.find("{")

    end = content.rfind("}")

    if start == -1 or end <= start:

        raise ValueError(
            "Groq returned invalid JSON."
        )

    return json.loads(
        content[start:end + 1]
    )


# ============================================================
# 6. JUDGE ONE QUESTION
# ============================================================


def judge_batch(client, batch, chunks):

    if len(batch) != 1:
        raise ValueError(
            "This version supports one question per request."
        )

    question = batch[0]
    qid = str(question["id"])

    candidates = get_candidates(question, chunks)

    if not candidates:
        raise ValueError(f"No valid candidates for {qid}")

    pending = {
        item["chunk_index"]: item
        for item in candidates
    }

    results = {}

    for attempt in range(1, MAX_RETRIES + 1):

        if not pending:
            break

        payload = {
            "question_id": qid,
            "question": question["query"],
            "topic": question.get("topic", "general"),
            "language": question.get("language", "unknown"),
            "candidates": [
                {
                    "chunk_index": index,
                    "passage": item["text"]
                }
                for index, item in pending.items()
            ]
        }

        prompt = f"""
You are an independent agricultural retrieval relevance evaluator.

Evaluate each candidate passage independently against the farmer's question.

SCORING:
0 = Completely irrelevant.
1 = Related topic but does not answer.
2 = Partially answers the question.
3 = Directly answers the question.

RULES:
1. Judge each passage independently.
2. Do not assume the source chunk is relevant.
3. Do not rely only on keyword matching.
4. Do not use outside knowledge.
5. Do not invent facts.
6. Preserve every chunk_index exactly.
7. Return exactly one judgment for every candidate.
8. Keep each reason short (maximum 15 words).
9. Scores must be integers: 0, 1, 2, or 3.

Return a JSON object in this exact structure:

{{
  "judgments": [
    {{
      "question_id": "{qid}",
      "chunk_index": 10,
      "score": 3,
      "reason": "The passage directly answers the question."
    }}
  ]
}}

DATA:
{json.dumps(payload, ensure_ascii=False)}
"""

        try:

            response = client.chat.completions.create(
                model=GROQ_MODEL,

                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a strict agricultural relevance evaluator. "
                            "Return only a valid JSON object with a judgments array."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],

                temperature=0,

                max_completion_tokens=2048,

                response_format={
                    "type": "json_object"
                }
            )

            choice = response.choices[0]

            print(
                f"{qid}: Finish reason: {choice.finish_reason}"
            )

            content = choice.message.content or ""

            print(
                f"{qid}: Response preview: {repr(content[:500])}"
            )

            if not content.strip():
                raise ValueError(
                    "Groq returned an empty response."
                )

            parsed = parse_json_response(content)

            judgments = parsed.get("judgments", [])

            if not isinstance(judgments, list):
                raise ValueError("Invalid judgments list.")

            newly_judged = 0

            for item in judgments:

                if not isinstance(item, dict):
                    continue

                returned_qid = str(
                    item.get("question_id", "")
                )

                try:
                    index = int(item["chunk_index"])
                    score = int(item["score"])
                except (KeyError, TypeError, ValueError):
                    continue

                if returned_qid != qid:
                    continue

                if index not in pending:
                    continue

                if score not in [0, 1, 2, 3]:
                    continue

                reason = str(
                    item.get("reason", "")
                ).strip()

                results[(qid, index)] = {
                    "score": score,
                    "reason": reason
                }

                del pending[index]
                newly_judged += 1

            print(
                f"{qid}: Received {newly_judged} valid judgments."
            )

            if pending:
                print(
                    f"{qid}: Still missing candidates: "
                    f"{list(pending.keys())}"
                )

        except Exception as error:

            print(
                f"{qid}: Attempt {attempt}/{MAX_RETRIES} failed: {error}"
            )

        if pending and attempt < MAX_RETRIES:
            time.sleep(min(5 * attempt, 20))

    if pending:
        raise RuntimeError(
            f"{qid}: Failed to judge candidates "
            f"{list(pending.keys())} after {MAX_RETRIES} attempts."
        )

    return results


# ============================================================
# 7. CHECKPOINT SAVE
# ============================================================

def save_checkpoint(judgments):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    data = []

    for (qid, index), result in judgments.items():

        data.append({

            "question_id": qid,

            "chunk_index": index,

            "score": result["score"],

            "reason": result["reason"]

        })

    temporary_file = CHECKPOINT_FILE.with_suffix(
        ".tmp"
    )

    with open(
        temporary_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )

    temporary_file.replace(
        CHECKPOINT_FILE
    )


# ============================================================
# 8. LOAD PREVIOUS CHECKPOINT
# ============================================================

def load_checkpoint():

    judgments = {}

    if not CHECKPOINT_FILE.exists():

        return judgments

    print("\nExisting checkpoint found.")

    saved = load_json(
        CHECKPOINT_FILE
    )

    for item in saved:

        key = (

            str(item["question_id"]),

            int(item["chunk_index"])

        )

        score = int(item["score"])

        if score not in [0, 1, 2, 3]:
            continue

        judgments[key] = {

            "score": score,

            "reason": str(
                item.get("reason", "")
            )

        }

    print(
        f"Recovered {len(judgments)} judgments."
    )

    return judgments


# ============================================================
# 9. VERIFY ALL QUESTIONS
# ============================================================


def verify_all(client, benchmark, chunks):

    all_judgments = load_checkpoint()

    total = len(benchmark)

    for position, question in enumerate(
        benchmark,
        start=1
    ):

        qid = str(question["id"])

        candidates = get_candidates(
            question,
            chunks
        )

        required_keys = {
            (qid, item["chunk_index"])
            for item in candidates
        }

        missing_keys = (
            required_keys - set(all_judgments)
        )

        if not missing_keys:

            print(
                f"[{position}/{total}] "
                f"{qid}: Already completed."
            )

            continue

        # IMPORTANT:
        # Extract integer chunk indices from tuples.
        missing_indices = sorted(
            index
            for question_id, index in missing_keys
        )

        question_copy = dict(question)

        # Do not include an already-judged source chunk.
        source_index = question.get(
            "source_chunk_index"
        )

        if source_index is not None:

            source_index = int(source_index)

            if (qid, source_index) not in missing_keys:

                question_copy["source_chunk_index"] = None

        # Only pass integer chunk indices.
        question_copy[
            "candidate_relevant_chunk_indices"
        ] = missing_indices

        # Remove alternative candidate list to avoid
        # accidentally including already-judged chunks.
        question_copy["faiss_top_5"] = []

        print(
            f"\n[{position}/{total}] "
            f"Judging {qid}..."
        )

        try:

            result = judge_batch(
                client,
                [question_copy],
                chunks
            )

            all_judgments.update(result)

            # Save after each completed question.
            save_checkpoint(all_judgments)

            print(
                f"{qid}: Completed. "
                f"Saved {len(all_judgments)} judgments."
            )

        except Exception:

            save_checkpoint(all_judgments)

            raise

        time.sleep(REQUEST_DELAY)

    return all_judgments


    all_judgments = load_checkpoint()

    total = len(benchmark)

    for position, question in enumerate(
        benchmark,
        start=1
    ):

        qid = str(
            question["id"]
        )

        candidates = get_candidates(
            question,
            chunks
        )

        required_keys = {

            (qid, item["chunk_index"])

            for item in candidates

        }

        missing_keys = (
            required_keys - set(all_judgments)
        )

        if not missing_keys:

            print(
                f"[{position}/{total}] "
                f"{qid}: Already completed."
            )

            continue

        # Only include missing candidate indices.
        missing_indices = [
            index
            for index in missing_keys
        ]

        question_copy = dict(question)

        # Exclude already judged source chunk.
        if (
            question.get("source_chunk_index")
            is not None
            and (
                qid,
                int(question["source_chunk_index"])
            ) not in missing_keys
        ):

            question_copy["source_chunk_index"] = None

        # Only ask Groq to judge missing candidates.
        question_copy["candidate_relevant_chunk_indices"] = (
            missing_indices
        )

        print(
            f"\n[{position}/{total}] "
            f"Judging {qid}..."
        )

        try:

            result = judge_batch(

                client,

                [question_copy],

                chunks

            )

            all_judgments.update(
                result
            )

            save_checkpoint(
                all_judgments
            )

            print(
                f"{qid}: Completed. "
                f"Saved {len(all_judgments)} judgments."
            )

        except Exception:

            # Preserve everything successfully judged.
            save_checkpoint(
                all_judgments
            )

            raise

        time.sleep(
            REQUEST_DELAY
        )

    return all_judgments


# ============================================================
# 10. BUILD VERIFIED BENCHMARK
# ============================================================

def build_verified_benchmark(
    benchmark,
    chunks,
    judgments
):

    verified = []

    for question in benchmark:

        qid = str(
            question["id"]
        )

        candidates = get_candidates(
            question,
            chunks
        )

        candidate_results = []

        relevant_indices = []

        manual_review_indices = []

        for candidate in candidates:

            index = candidate["chunk_index"]

            key = (qid, index)

            if key not in judgments:

                raise ValueError(
                    f"Missing final judgment: {key}"
                )

            judgment = judgments[key]

            score = judgment["score"]

            is_relevant = (
                score >= RELEVANT_THRESHOLD
            )

            if is_relevant:

                relevant_indices.append(
                    index
                )

            if score == 2:

                manual_review_indices.append(
                    index
                )

            candidate_results.append({

                "chunk_index": index,

                "score": score,

                "label": (
                    "relevant"
                    if is_relevant
                    else "not_relevant"
                ),

                "reason": judgment["reason"],

                "manual_review": (
                    score == 2
                )

            })

        result = dict(question)

        result["automatic_relevance_judgments"] = (
            candidate_results
        )

        result["relevant_chunk_indices"] = (
            relevant_indices
        )

        result["manual_review_chunk_indices"] = (
            manual_review_indices
        )

        result["relevance_verified"] = False

        result["verification_method"] = (
            "Groq LLM relevance judge"
        )

        result["verification_model"] = (
            GROQ_MODEL
        )

        verified.append(result)

    return verified


# ============================================================
# 11. EXPORT CSV
# ============================================================

def export_csv(verified):

    fields = [

        "question_id",

        "topic",

        "language",

        "query",

        "chunk_index",

        "relevance_score",

        "relevance_label",

        "reason",

        "manual_review"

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

        for question in verified:

            for item in question[
                "automatic_relevance_judgments"
            ]:

                writer.writerow({

                    "question_id": question["id"],

                    "topic": question.get(
                        "topic",
                        ""
                    ),

                    "language": question.get(
                        "language",
                        ""
                    ),

                    "query": question["query"],

                    "chunk_index": (
                        item["chunk_index"]
                    ),

                    "relevance_score": (
                        item["score"]
                    ),

                    "relevance_label": (
                        item["label"]
                    ),

                    "reason": item["reason"],

                    "manual_review": (
                        "YES"
                        if item["manual_review"]
                        else "NO"
                    )

                })


# ============================================================
# 12. SAVE SUMMARY
# ============================================================

def save_summary(verified):

    score_counts = Counter()

    label_counts = Counter()

    manual_review_count = 0

    total_candidates = 0

    for question in verified:

        for item in question[
            "automatic_relevance_judgments"
        ]:

            total_candidates += 1

            score_counts[
                item["score"]
            ] += 1

            label_counts[
                item["label"]
            ] += 1

            if item["manual_review"]:

                manual_review_count += 1

    summary = {

        "total_questions": len(verified),

        "total_candidate_judgments": total_candidates,

        "score_distribution": {

            str(key): value

            for key, value in sorted(
                score_counts.items()
            )

        },

        "label_distribution": dict(
            label_counts
        ),

        "relevant_threshold": (
            RELEVANT_THRESHOLD
        ),

        "manual_review_candidates": (
            manual_review_count
        ),

        "verification_model": GROQ_MODEL,

        "verification_status": (
            "AUTOMATIC - HUMAN REVIEW REQUIRED "
            "FOR FINAL RESEARCH GROUND TRUTH"
        )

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

    return summary


# ============================================================
# 13. MAIN
# ============================================================

def main():

    print("=" * 65)

    print(
        "AgriGPT Automatic Relevance Verification"
    )

    print("=" * 65)

    print(
        f"Project root: {PROJECT_ROOT}"
    )

    print(
        f"Chunks file: {CHUNKS_FILE}"
    )

    print(
        f"Benchmark: {BENCHMARK_FILE}"
    )

    print(
        f"Groq model: {GROQ_MODEL}"
    )

    chunks, benchmark = load_data()

    # Validate all original indices before making API calls.
    for question in benchmark:

        get_candidates(
            question,
            chunks
        )

    client = initialize_groq()

    judgments = verify_all(
        client,
        benchmark,
        chunks
    )

    verified = build_verified_benchmark(
        benchmark,
        chunks,
        judgments
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save JSON.

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            verified,
            file,
            ensure_ascii=False,
            indent=2
        )

    # Save CSV.

    export_csv(
        verified
    )

    # Save summary.

    summary = save_summary(
        verified
    )

    print("\n" + "=" * 65)

    print(
        "RELEVANCE VERIFICATION COMPLETED"
    )

    print("=" * 65)

    print(
        f"Questions: {summary['total_questions']}"
    )

    print(
        f"Judgments: "
        f"{summary['total_candidate_judgments']}"
    )

    print(
        f"Score distribution: "
        f"{summary['score_distribution']}"
    )

    print(
        f"Relevant candidates: "
        f"{summary['label_distribution'].get('relevant', 0)}"
    )

    print(
        f"Manual review required: "
        f"{summary['manual_review_candidates']}"
    )

    print("\nOUTPUT FILES:")

    print(OUTPUT_JSON)

    print(OUTPUT_CSV)

    print(OUTPUT_SUMMARY)

    print(CHECKPOINT_FILE)

    print(
        "\nOriginal benchmark and RAG files were not modified."
    )

    print(
        "Automatic labels must be reviewed before "
        "being treated as final ground truth."
    )


if __name__ == "__main__":

    main()
