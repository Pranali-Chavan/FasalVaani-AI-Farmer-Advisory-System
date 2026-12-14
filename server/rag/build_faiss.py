import os
import json

import faiss
import numpy as np

from sentence_transformers import SentenceTransformer


# =========================================================
# CONFIGURATION
# =========================================================

# This script is located in:
# E:\datasets\rag\build_faiss.py

RAG_FOLDER = os.path.dirname(
    os.path.abspath(__file__)
)


# Cleaned chunks created by clean_rag_chunks.py
INPUT_FILE = os.path.join(
    RAG_FOLDER,
    "clean_chunks.json"
)


# FAISS index
INDEX_FILE = os.path.join(
    RAG_FOLDER,
    "faiss.index"
)


# Mapping between FAISS vector IDs
# and the original chunks
CHUNKS_FILE = os.path.join(
    RAG_FOLDER,
    "chunks.json"
)


# =========================================================
# EMBEDDING MODEL
# =========================================================

# Lightweight multilingual model.
#
# Supports multilingual retrieval and is much
# smaller than BGE-M3.

EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


# Number of chunks processed at once
BATCH_SIZE = 16


# =========================================================
# START
# =========================================================

print()
print("=" * 70)
print("BUILDING FAISS RAG INDEX")
print("=" * 70)

print()
print(
    f"RAG folder:"
)

print(
    RAG_FOLDER
)

print()
print(
    f"Input file:"
)

print(
    INPUT_FILE
)


# =========================================================
# CHECK INPUT
# =========================================================

if not os.path.exists(
    INPUT_FILE
):

    raise FileNotFoundError(
        "\n\nclean_chunks.json was not found.\n\n"
        f"Expected location:\n{INPUT_FILE}\n\n"
        "First run:\n"
        "python clean_rag_chunks.py"
    )


# =========================================================
# LOAD CLEANED CHUNKS
# =========================================================

print()
print(
    "Loading cleaned chunks..."
)


with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as f:

    chunks = json.load(f)


if not isinstance(
    chunks,
    list
):

    raise ValueError(
        "clean_chunks.json must contain "
        "a JSON list."
    )


print(
    f"Total cleaned chunks loaded: "
    f"{len(chunks)}"
)


# =========================================================
# PREPARE CHUNKS
# =========================================================

valid_chunks = []

embedding_texts = []


print()
print(
    "Preparing chunks..."
)


for chunk in chunks:

    # -----------------------------------------------------
    # Make sure chunk is a dictionary
    # -----------------------------------------------------

    if not isinstance(
        chunk,
        dict
    ):

        continue


    # -----------------------------------------------------
    # Get source text
    # -----------------------------------------------------

    text = str(
        chunk.get(
            "text",
            ""
        )
    ).strip()


    # Skip empty chunks
    if not text:

        continue


    # -----------------------------------------------------
    # Build embedding text
    # -----------------------------------------------------
    #
    # We include section and topic because they can
    # help semantic retrieval.
    #
    # The actual original text is NOT modified.

    section = str(
        chunk.get(
            "section",
            ""
        )
    ).strip()


    topic = str(
        chunk.get(
            "topic",
            ""
        )
    ).strip()


    embedding_text = (
        f"Section: {section}\n"
        f"Topic: {topic}\n"
        f"{text}"
    )


    embedding_texts.append(
        embedding_text
    )


    # Keep the ORIGINAL chunk
    # for later retrieval.

    valid_chunks.append(
        chunk
    )


print(
    f"Valid chunks for indexing: "
    f"{len(valid_chunks)}"
)


# =========================================================
# SAFETY CHECK
# =========================================================

if len(valid_chunks) == 0:

    raise ValueError(
        "No valid chunks were found."
    )


# =========================================================
# LOAD EMBEDDING MODEL
# =========================================================

print()
print("=" * 70)

print(
    "LOADING EMBEDDING MODEL"
)

print("=" * 70)

print()
print(
    EMBEDDING_MODEL
)

print()
print(
    "The model will be downloaded the first time "
    "you run this script."
)

print(
    "It will be cached locally for future runs."
)


model = SentenceTransformer(
    EMBEDDING_MODEL
)


print()
print(
    "Embedding model loaded successfully."
)


# =========================================================
# CREATE EMBEDDINGS
# =========================================================

print()
print("=" * 70)

print(
    "CREATING EMBEDDINGS"
)

print("=" * 70)

print()

print(
    f"Chunks to embed: "
    f"{len(embedding_texts)}"
)

print(
    f"Batch size: "
    f"{BATCH_SIZE}"
)

print()


embeddings = model.encode(

    embedding_texts,

    batch_size=BATCH_SIZE,

    show_progress_bar=True,

    # Normalize vectors so that
    # Inner Product behaves like
    # cosine similarity.

    normalize_embeddings=True
)


# =========================================================
# CONVERT TO FLOAT32
# =========================================================

embeddings = np.asarray(
    embeddings,
    dtype="float32"
)


print()
print(
    "Embeddings created successfully."
)

print(
    f"Embedding shape: "
    f"{embeddings.shape}"
)


# =========================================================
# CHECK EMBEDDING COUNT
# =========================================================

if len(embeddings) != len(
    valid_chunks
):

    raise RuntimeError(
        "Number of embeddings does not "
        "match number of chunks."
    )


# =========================================================
# GET VECTOR DIMENSION
# =========================================================

dimension = embeddings.shape[1]


print()
print(
    f"Vector dimension: "
    f"{dimension}"
)


# =========================================================
# CREATE FAISS INDEX
# =========================================================

print()
print("=" * 70)

print(
    "CREATING FAISS INDEX"
)

print("=" * 70)

print()


# IndexFlatIP = Inner Product similarity.
#
# Because embeddings are normalized,
# Inner Product is equivalent to
# cosine similarity.

index = faiss.IndexFlatIP(
    dimension
)


# =========================================================
# ADD EMBEDDINGS
# =========================================================

print(
    "Adding embeddings to FAISS..."
)


index.add(
    embeddings
)


print()
print(
    f"Vectors stored in FAISS: "
    f"{index.ntotal}"
)


# =========================================================
# SAFETY CHECK
# =========================================================

if index.ntotal != len(
    valid_chunks
):

    raise RuntimeError(
        "FAISS vector count does not "
        "match chunk count."
    )


# =========================================================
# SAVE FAISS INDEX
# =========================================================

print()
print(
    "Saving FAISS index..."
)


faiss.write_index(
    index,
    INDEX_FILE
)


print()
print(
    f"FAISS index saved:"
)

print(
    INDEX_FILE
)


# =========================================================
# SAVE CHUNK MAPPING
# =========================================================

print()
print(
    "Saving chunk mapping..."
)


with open(
    CHUNKS_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        valid_chunks,
        f,
        ensure_ascii=False,
        indent=2
    )


print()
print(
    f"Chunk mapping saved:"
)

print(
    CHUNKS_FILE
)


# =========================================================
# FINAL REPORT
# =========================================================

print()
print("=" * 70)

print(
    "FAISS RAG INDEX CREATED SUCCESSFULLY"
)

print("=" * 70)

print()

print(
    f"Input chunks       : "
    f"{len(chunks)}"
)

print(
    f"Indexed chunks     : "
    f"{len(valid_chunks)}"
)

print(
    f"FAISS vectors      : "
    f"{index.ntotal}"
)

print(
    f"Vector dimension   : "
    f"{dimension}"
)

print()

print(
    "Created files:"
)

print(
    f"  {INDEX_FILE}"
)

print(
    f"  {CHUNKS_FILE}"
)

print()

print(
    "Embedding model:"
)

print(
    f"  {EMBEDDING_MODEL}"
)

print()

print("=" * 70)
print("BUILD COMPLETE")
print("=" * 70)