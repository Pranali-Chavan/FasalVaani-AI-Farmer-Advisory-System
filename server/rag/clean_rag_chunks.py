import os
import json
import re
import hashlib


# =========================================================
# CONFIGURATION
# =========================================================

# Project root:
# E:\datasets
BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


# Original chunks
INPUT_FILE = os.path.join(
    BASE_DIR,
    "classified",
    "sft_candidates.json"
)


# Cleaned RAG chunks
RAG_FOLDER = os.path.dirname(
    os.path.abspath(__file__)
)


OUTPUT_FILE = os.path.join(
    RAG_FOLDER,
    "clean_chunks.json"
)


# Report showing what was removed
REPORT_FILE = os.path.join(
    RAG_FOLDER,
    "rag_cleaning_report.json"
)


# Minimum number of characters for a useful chunk
MIN_TEXT_LENGTH = 80


# =========================================================
# TEXT NORMALIZATION
# =========================================================

def normalize_text(text):
    """
    Normalize text ONLY for comparison.

    The original text is NOT changed using this function.
    """

    text = text.lower()

    # Normalize whitespace
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# =========================================================
# CREATE HASH
# =========================================================

def text_hash(text):

    normalized = normalize_text(
        text
    )

    return hashlib.sha256(
        normalized.encode(
            "utf-8"
        )
    ).hexdigest()


# =========================================================
# CLEAN TEXT
# =========================================================

def clean_text(text):

    if not isinstance(
        text,
        str
    ):
        return ""

    # Remove null characters
    text = text.replace(
        "\x00",
        ""
    )

    # Normalize Windows line endings
    text = text.replace(
        "\r\n",
        "\n"
    )

    text = text.replace(
        "\r",
        "\n"
    )

    # Remove excessive spaces/tabs
    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    # Collapse excessive blank lines
    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text.strip()


# =========================================================
# CHECK METADATA
# =========================================================

def valid_metadata(chunk):

    required_fields = [
        "id",
        "source",
        "page",
        "section",
        "text"
    ]

    for field in required_fields:

        if field not in chunk:

            return False

        value = chunk[field]

        if value is None:

            return False

        if isinstance(
            value,
            str
        ) and not value.strip():

            return False

    return True


# =========================================================
# CHECK OBVIOUSLY BAD TEXT
# =========================================================

def looks_like_bad_chunk(text):

    normalized = normalize_text(
        text
    )

    # Too short
    if len(normalized) < MIN_TEXT_LENGTH:

        return True


    # Only punctuation/symbols
    if not re.search(
        r"[a-zA-Z\u0900-\u097F]",
        normalized
    ):

        return True


    return False


# =========================================================
# LOAD DATA
# =========================================================

print()
print("=" * 70)
print("RAG CHUNK CLEANING")
print("=" * 70)

print()
print(
    f"Input : {INPUT_FILE}"
)

print(
    f"Output: {OUTPUT_FILE}"
)


if not os.path.exists(
    INPUT_FILE
):

    raise FileNotFoundError(
        "\nInput file not found:\n"
        f"{INPUT_FILE}"
    )


with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as f:

    chunks = json.load(
        f
    )


if not isinstance(
    chunks,
    list
):

    raise ValueError(
        "Input JSON must contain a list of chunks."
    )


print()
print(
    f"Original chunks: {len(chunks)}"
)


# =========================================================
# CLEANING
# =========================================================

clean_chunks = []

seen_hashes = set()

seen_ids = set()


stats = {

    "original": len(chunks),

    "kept": 0,

    "removed_missing_metadata": 0,

    "removed_empty": 0,

    "removed_too_short": 0,

    "removed_duplicate_text": 0,

    "removed_duplicate_id": 0
}


for chunk in chunks:

    # -----------------------------------------------------
    # Make sure chunk is an object
    # -----------------------------------------------------

    if not isinstance(
        chunk,
        dict
    ):

        stats[
            "removed_missing_metadata"
        ] += 1

        continue


    # -----------------------------------------------------
    # Metadata validation
    # -----------------------------------------------------

    if not valid_metadata(
        chunk
    ):

        stats[
            "removed_missing_metadata"
        ] += 1

        continue


    # -----------------------------------------------------
    # Clean text
    # -----------------------------------------------------

    original_text = chunk.get(
        "text",
        ""
    )

    cleaned_text = clean_text(
        original_text
    )


    if not cleaned_text:

        stats[
            "removed_empty"
        ] += 1

        continue


    # -----------------------------------------------------
    # Length check
    # -----------------------------------------------------

    if len(cleaned_text) < MIN_TEXT_LENGTH:

        stats[
            "removed_too_short"
        ] += 1

        continue


    # -----------------------------------------------------
    # Duplicate ID
    # -----------------------------------------------------

    chunk_id = str(
        chunk.get(
            "id"
        )
    )


    if chunk_id in seen_ids:

        stats[
            "removed_duplicate_id"
        ] += 1

        continue


    # -----------------------------------------------------
    # Duplicate text
    # -----------------------------------------------------

    current_hash = text_hash(
        cleaned_text
    )


    if current_hash in seen_hashes:

        stats[
            "removed_duplicate_text"
        ] += 1

        continue


    # -----------------------------------------------------
    # Keep chunk
    # -----------------------------------------------------

    cleaned_chunk = dict(
        chunk
    )

    cleaned_chunk[
        "text"
    ] = cleaned_text


    clean_chunks.append(
        cleaned_chunk
    )

    seen_ids.add(
        chunk_id
    )

    seen_hashes.add(
        current_hash
    )

    stats[
        "kept"
    ] += 1


# =========================================================
# SAVE CLEAN CHUNKS
# =========================================================

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        clean_chunks,
        f,
        ensure_ascii=False,
        indent=2
    )


# =========================================================
# SAVE REPORT
# =========================================================

stats[
    "removed_total"
] = (
    stats["original"]
    - stats["kept"]
)


with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        stats,
        f,
        ensure_ascii=False,
        indent=2
    )


# =========================================================
# FINAL REPORT
# =========================================================

print()
print("=" * 70)
print("RAG CLEANING COMPLETED")
print("=" * 70)

print(
    f"Original chunks           : "
    f"{stats['original']}"
)

print(
    f"Kept chunks               : "
    f"{stats['kept']}"
)

print(
    f"Removed chunks            : "
    f"{stats['removed_total']}"
)

print(
    f"Missing metadata          : "
    f"{stats['removed_missing_metadata']}"
)

print(
    f"Empty chunks              : "
    f"{stats['removed_empty']}"
)

print(
    f"Too short                 : "
    f"{stats['removed_too_short']}"
)

print(
    f"Duplicate text            : "
    f"{stats['removed_duplicate_text']}"
)

print(
    f"Duplicate IDs             : "
    f"{stats['removed_duplicate_id']}"
)

print()
print(
    f"Clean file:"
)

print(
    OUTPUT_FILE
)

print()
print(
    f"Report:"
)

print(
    REPORT_FILE
)

print("=" * 70)