import os
import json
import re
from collections import Counter

INPUT_FOLDER = "chunks"
OUTPUT_FOLDER = "validated"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ---------------------------------------------------------
# Basic checks
# ---------------------------------------------------------

def validate_chunk(chunk):

    problems = []

    source = chunk.get("source")
    page = chunk.get("page")
    section = chunk.get("section")
    text = chunk.get("text")

    # Missing metadata
    if not source:
        problems.append("missing_source")

    if page is None:
        problems.append("missing_page")

    if not section:
        problems.append("missing_section")

    if not text:
        problems.append("empty_text")
        return problems

    # Very short text
    word_count = len(text.split())

    if word_count < 10:
        problems.append("very_short")

    # Extremely long text
    if word_count > 400:
        problems.append("very_long")

    # Suspicious extraction artifacts
    if "�" in text:
        problems.append("invalid_character")

    # Excessive repeated characters
    if re.search(r"(.)\1{5,}", text):
        problems.append("repeated_characters")

    # Too many strange symbols
    alphanumeric = sum(
        c.isalnum() or c.isspace()
        for c in text
    )

    if len(text) > 0:

        normal_ratio = alphanumeric / len(text)

        if normal_ratio < 0.65:
            problems.append("many_special_characters")

    return problems


# ---------------------------------------------------------
# Process all chunk files
# ---------------------------------------------------------

all_chunks = []
all_problems = []

for filename in os.listdir(INPUT_FOLDER):

    if not filename.lower().endswith(".json"):
        continue

    input_path = os.path.join(
        INPUT_FOLDER,
        filename
    )

    print(f"\nChecking: {filename}")

    with open(
        input_path,
        "r",
        encoding="utf-8"
    ) as f:

        chunks = json.load(f)

    valid_chunks = []

    for chunk in chunks:

        problems = validate_chunk(chunk)

        if problems:

            all_problems.append({
                "id": chunk.get("id"),
                "source": chunk.get("source"),
                "page": chunk.get("page"),
                "section": chunk.get("section"),
                "problems": problems,
                "text": chunk.get("text", "")
            })

        else:

            valid_chunks.append(chunk)
            all_chunks.append(chunk)

    # Save validated chunks for this PDF
    output_path = os.path.join(
        OUTPUT_FOLDER,
        filename
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            valid_chunks,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(
        f"Total: {len(chunks)} | "
        f"Passed: {len(valid_chunks)} | "
        f"Flagged: {len(chunks) - len(valid_chunks)}"
    )


# ---------------------------------------------------------
# Check duplicate chunks
# ---------------------------------------------------------

texts = [
    chunk["text"].strip().lower()
    for chunk in all_chunks
]

counts = Counter(texts)

duplicates = []

for chunk in all_chunks:

    text_key = chunk["text"].strip().lower()

    if counts[text_key] > 1:

        duplicates.append({
            "id": chunk["id"],
            "source": chunk["source"],
            "page": chunk["page"],
            "section": chunk["section"],
            "text": chunk["text"],
            "duplicate_count": counts[text_key]
        })


# ---------------------------------------------------------
# Save problem report
# ---------------------------------------------------------

with open(
    os.path.join(
        OUTPUT_FOLDER,
        "validation_report.json"
    ),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        all_problems,
        f,
        ensure_ascii=False,
        indent=2
    )


# ---------------------------------------------------------
# Save duplicate report
# ---------------------------------------------------------

with open(
    os.path.join(
        OUTPUT_FOLDER,
        "duplicates.json"
    ),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        duplicates,
        f,
        ensure_ascii=False,
        indent=2
    )


# ---------------------------------------------------------
# Summary
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("VALIDATION COMPLETE")
print("=" * 60)

print(f"Total chunks: {len(all_chunks)}")
print(f"Flagged chunks: {len(all_problems)}")
print(f"Duplicate chunks: {len(duplicates)}")

print("\nReports created:")
print("validated/")
print("├── validation_report.json")
print("└── duplicates.json")