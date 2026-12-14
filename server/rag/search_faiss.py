import os
import json

import faiss
import numpy as np

from sentence_transformers import SentenceTransformer


# =========================================================
# CONFIGURATION
# =========================================================

# This script is located in:
# E:\datasets\rag\search_faiss.py

RAG_FOLDER = os.path.dirname(
    os.path.abspath(__file__)
)


# FAISS index created by build_faiss.py
INDEX_FILE = os.path.join(
    RAG_FOLDER,
    "faiss.index"
)


# Chunk information corresponding to FAISS vectors
CHUNKS_FILE = os.path.join(
    RAG_FOLDER,
    "chunks.json"
)


# =========================================================
# IMPORTANT
# =========================================================
# This MUST be the same embedding model used when
# creating faiss.index.
#
# build_faiss.py uses this model.
# Therefore search_faiss.py must use it too.

EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


# Number of chunks to retrieve
TOP_K = 5


# =========================================================
# CHECK FILES
# =========================================================

print()
print("=" * 70)
print("FAISS RAG SEARCH")
print("=" * 70)


if not os.path.exists(INDEX_FILE):

    raise FileNotFoundError(
        "\nFAISS index not found.\n\n"
        f"Expected:\n{INDEX_FILE}\n\n"
        "First run:\n"
        "python build_faiss.py"
    )


if not os.path.exists(CHUNKS_FILE):

    raise FileNotFoundError(
        "\nChunk mapping file not found.\n\n"
        f"Expected:\n{CHUNKS_FILE}\n\n"
        "First run:\n"
        "python build_faiss.py"
    )


# =========================================================
# LOAD FAISS INDEX
# =========================================================

print()
print("Loading FAISS index...")

index = faiss.read_index(
    INDEX_FILE
)

print(
    f"FAISS vectors loaded: "
    f"{index.ntotal}"
)


# =========================================================
# LOAD CHUNKS
# =========================================================

print()
print("Loading chunk mapping...")

with open(
    CHUNKS_FILE,
    "r",
    encoding="utf-8"
) as f:

    chunks = json.load(f)


print(
    f"Chunks loaded: "
    f"{len(chunks)}"
)


# =========================================================
# SAFETY CHECK
# =========================================================

if index.ntotal != len(chunks):

    raise RuntimeError(
        "\nFAISS/chunk mismatch!\n\n"
        f"FAISS vectors : {index.ntotal}\n"
        f"Chunks        : {len(chunks)}\n\n"
        "Rebuild the FAISS index using:\n"
        "python build_faiss.py"
    )


# =========================================================
# LOAD EMBEDDING MODEL
# =========================================================

print()
print("Loading embedding model...")

print(
    EMBEDDING_MODEL
)

model = SentenceTransformer(
    EMBEDDING_MODEL
)

print(
    "Embedding model loaded successfully."
)


# =========================================================
# SHOW INFORMATION
# =========================================================

print()
print("=" * 70)
print("RAG SEARCH READY")
print("=" * 70)

print(
    f"Vectors       : {index.ntotal}"
)

print(
    f"Chunks        : {len(chunks)}"
)

print(
    f"Embedding     : {EMBEDDING_MODEL}"
)

print(
    f"Top-K         : {TOP_K}"
)

print()
print(
    "Enter a farmer question."
)

print(
    "Type 'exit' to stop."
)

print("=" * 70)


# =========================================================
# SEARCH FUNCTION
# =========================================================

def search_faiss(
    query,
    top_k=TOP_K
):

    # -----------------------------------------------------
    # Convert question into embedding
    # -----------------------------------------------------

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )


    # -----------------------------------------------------
    # Convert to float32
    # -----------------------------------------------------

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )


    # -----------------------------------------------------
    # Search FAISS
    # -----------------------------------------------------

    scores, indices = index.search(
        query_embedding,
        top_k
    )


    results = []


    # -----------------------------------------------------
    # Convert FAISS results into chunk information
    # -----------------------------------------------------

    for score, vector_index in zip(
        scores[0],
        indices[0]
    ):

        vector_index = int(
            vector_index
        )


        # FAISS can return -1 when there
        # isn't a valid result.

        if vector_index < 0:

            continue


        # Safety check

        if vector_index >= len(chunks):

            continue


        chunk = chunks[
            vector_index
        ]


        result = {

            "rank": len(results) + 1,

            "score": float(score),

            "chunk_index":
                vector_index,

            "chunk_id":
                chunk.get(
                    "id",
                    ""
                ),

            "source":
                chunk.get(
                    "source",
                    ""
                ),

            "page":
                chunk.get(
                    "page",
                    ""
                ),

            "section":
                chunk.get(
                    "section",
                    ""
                ),

            "topic":
                chunk.get(
                    "topic",
                    ""
                ),

            "text":
                chunk.get(
                    "text",
                    ""
                )
        }


        results.append(
            result
        )


    return results


# =========================================================
# DISPLAY SEARCH RESULTS
# =========================================================

def display_results(
    query,
    results
):

    print()
    print()
    print("=" * 70)

    print(
        "SEARCH QUERY"
    )

    print(
        query
    )

    print("=" * 70)


    if not results:

        print()
        print(
            "No results found."
        )

        print("=" * 70)

        return


    for result in results:

        print()

        print(
            f"[RESULT {result['rank']}]"
        )

        print(
            "-" * 70
        )

        print(
            f"Similarity : "
            f"{result['score']:.4f}"
        )

        print(
            f"Chunk ID   : "
            f"{result['chunk_id']}"
        )

        print(
            f"Source     : "
            f"{result['source']}"
        )

        print(
            f"Page       : "
            f"{result['page']}"
        )

        print(
            f"Section    : "
            f"{result['section']}"
        )

        print(
            f"Topic      : "
            f"{result['topic']}"
        )

        print()

        print(
            "SOURCE TEXT:"
        )

        print(
            result["text"]
        )

        print(
            "-" * 70
        )


    print()
    print("=" * 70)


# =========================================================
# INTERACTIVE SEARCH LOOP
# =========================================================

while True:

    print()

    try:

        query = input(
            "Farmer question: "
        ).strip()

    except KeyboardInterrupt:

        print()
        print(
            "\nSearch stopped."
        )

        break

    except EOFError:

        print()
        print(
            "\nSearch stopped."
        )

        break


    # -----------------------------------------------------
    # Exit
    # -----------------------------------------------------

    if query.lower() in {
        "exit",
        "quit",
        "q"
    }:

        print()
        print(
            "Exiting FAISS search."
        )

        break


    # -----------------------------------------------------
    # Empty query
    # -----------------------------------------------------

    if not query:

        print(
            "Please enter a question."
        )

        continue


    # -----------------------------------------------------
    # Search
    # -----------------------------------------------------

    try:

        results = search_faiss(
            query,
            TOP_K
        )


        display_results(
            query,
            results
        )


    except Exception as e:

        print()
        print(
            "ERROR DURING SEARCH:"
        )

        print(
            str(e)
        )