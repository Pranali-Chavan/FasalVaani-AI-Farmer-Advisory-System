import os
import json
import re

INPUT_FOLDER = "structured"
OUTPUT_FOLDER = "chunks"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ---------------------------------------------------------
# Clean only whitespace
# ---------------------------------------------------------

def normalize_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ---------------------------------------------------------
# Split text into sentences
# ---------------------------------------------------------

def split_sentences(text):

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


# ---------------------------------------------------------
# Create chunks without breaking sentences
# ---------------------------------------------------------

def create_chunks(text, max_words=250, overlap_sentences=1):

    sentences = split_sentences(text)

    chunks = []

    current = []
    current_words = 0

    for sentence in sentences:

        sentence_words = len(sentence.split())

        # If adding this sentence exceeds the limit,
        # save the current chunk first.
        if (
            current
            and current_words + sentence_words > max_words
        ):

            chunks.append(
                " ".join(current)
            )

            # Keep the last sentence as overlap
            if overlap_sentences > 0:
                current = current[-overlap_sentences:]
                current_words = len(
                    " ".join(current).split()
                )
            else:
                current = []
                current_words = 0

        current.append(sentence)
        current_words += sentence_words

    # Save remaining text
    if current:
        chunks.append(
            " ".join(current)
        )

    return chunks


# ---------------------------------------------------------
# Process all structured JSON files
# ---------------------------------------------------------

global_chunk_id = 1

for filename in os.listdir(INPUT_FOLDER):

    if not filename.lower().endswith(".json"):
        continue

    input_path = os.path.join(
        INPUT_FOLDER,
        filename
    )

    print(f"\nProcessing: {filename}")

    with open(
        input_path,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    output_chunks = []

    for record in data:

        source = record.get("source", "")
        page = record.get("page")
        section = record.get(
            "section",
            "General"
        )

        text = normalize_text(
            record.get("text", "")
        )

        if not text:
            continue

        chunks = create_chunks(
            text,
            max_words=250,
            overlap_sentences=1
        )

        for chunk in chunks:

            output_chunks.append({
                "id": f"chunk_{global_chunk_id:06d}",
                "source": source,
                "page": page,
                "section": section,
                "text": chunk
            })

            global_chunk_id += 1

    # -----------------------------------------------------
    # Save chunks
    # -----------------------------------------------------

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
            output_chunks,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(
        f"✓ Created {len(output_chunks)} chunks"
    )


print("\nChunking completed!")