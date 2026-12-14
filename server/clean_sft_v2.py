import os
import json
import re
import random
from difflib import SequenceMatcher


# =========================================================
# CONFIGURATION
# =========================================================

INPUT_FILE = "sft/generated_sft.jsonl"

OUTPUT_FOLDER = "sft"

CLEAN_FILE = os.path.join(
    OUTPUT_FOLDER,
    "clean_sft_v2.jsonl"
)

TRAIN_FILE = os.path.join(
    OUTPUT_FOLDER,
    "train.jsonl"
)

VALIDATION_FILE = os.path.join(
    OUTPUT_FOLDER,
    "validation.jsonl"
)

REJECTED_FILE = os.path.join(
    OUTPUT_FOLDER,
    "rejected_sft_v2.jsonl"
)

REPORT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "cleaning_report_v2.json"
)


# =========================================================
# TRAIN / VALIDATION
# =========================================================

VALIDATION_RATIO = 0.10

RANDOM_SEED = 42


# =========================================================
# DUPLICATE SETTINGS
# =========================================================

# Higher = stricter
NEAR_DUPLICATE_THRESHOLD = 0.88


# =========================================================
# CREATE OUTPUT DIRECTORY
# =========================================================

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# =========================================================
# STATISTICS
# =========================================================

stats = {
    "input_records": 0,
    "accepted_records": 0,
    "rejected_records": 0,

    "malformed_json": 0,

    "missing_question": 0,
    "missing_answer": 0,

    "empty_question": 0,
    "empty_answer": 0,

    "metadata_question": 0,
    "document_question": 0,

    "non_answer": 0,

    "weak_question": 0,
    "weak_answer": 0,

    "exact_duplicate": 0,
    "near_duplicate": 0,

    "train_records": 0,
    "validation_records": 0
}


# =========================================================
# TEXT NORMALIZATION
# =========================================================

def normalize_text(text):

    if not isinstance(
        text,
        str
    ):
        return ""

    text = text.lower()

    # Normalize common Unicode punctuation
    replacements = {
        "–": "-",
        "—": "-",
        "-": "-",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'"
    }

    for old, new in replacements.items():
        text = text.replace(
            old,
            new
        )

    # Remove URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # Remove punctuation but preserve Unicode letters
    text = re.sub(
        r"[^\w\s]",
        " ",
        text,
        flags=re.UNICODE
    )

    # Normalize whitespace
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# =========================================================
# TOKEN SET
# =========================================================

def get_tokens(text):

    normalized = normalize_text(
        text
    )

    if not normalized:
        return set()

    return set(
        normalized.split()
    )


# =========================================================
# QUESTION TYPE
# =========================================================

def question_similarity(
    q1,
    q2
):

    q1 = normalize_text(
        q1
    )

    q2 = normalize_text(
        q2
    )

    if not q1 or not q2:
        return 0.0

    # Character similarity
    char_similarity = SequenceMatcher(
        None,
        q1,
        q2
    ).ratio()

    # Token similarity
    tokens1 = get_tokens(q1)
    tokens2 = get_tokens(q2)

    if not tokens1 or not tokens2:

        token_similarity = 0.0

    else:

        intersection = len(
            tokens1 & tokens2
        )

        union = len(
            tokens1 | tokens2
        )

        token_similarity = (
            intersection / union
        )

    return (
        0.55 * char_similarity
        +
        0.45 * token_similarity
    )


# =========================================================
# METADATA / DOCUMENT QUESTIONS
# =========================================================

def classify_question(question):

    q = normalize_text(
        question
    )

    # -----------------------------------------------------
    # Publication / document metadata
    # -----------------------------------------------------

    metadata_patterns = [

        r"\bwho is the author",
        r"\bwho are the authors",
        r"\bwho wrote",
        r"\bauthor of the",
        r"\bauthors of the",

        r"\bpublication date",
        r"\bwhen was .* published",
        r"\bwhen was .* printed",
        r"\bwhen was .* published",
        r"\bwhen was .* printed",

        r"\bpublisher",
        r"\bpublished by",
        r"\bprinted by",

        r"\btelephone number",
        r"\bphone number",
        r"\bcontact number",
        r"\bcontact information",

        r"\bcopyright",
        r"\bisbn",
        r"\bedition",

        r"\backnowledg",
        r"\bwho is thanked",
        r"\bwho were thanked",

        r"\bpublication number",
        r"\bdocument number",
        r"\breference number"
    ]

    for pattern in metadata_patterns:

        if re.search(
            pattern,
            q
        ):

            return "metadata"


    # -----------------------------------------------------
    # Document-oriented questions
    # -----------------------------------------------------

    document_patterns = [

        r"\bwhat is the title",
        r"\bwhat is the name of the document",
        r"\bwhat is the name of the book",
        r"\bwhat is this document",
        r"\bwhat is this bulletin",
        r"\bwhat is the purpose of this document",
        r"\bwhat does this document",
        r"\bwhat does this bulletin",
        r"\bwhat page",
        r"\bwhich page",
        r"\bhow many pages",
        r"\bpage range",
        r"\bwhere was the document",
        r"\bwhere was this book",
        r"\bwho is this document for"
    ]

    for pattern in document_patterns:

        if re.search(
            pattern,
            q
        ):

            return "document"

    return None


# =========================================================
# NON-ANSWER DETECTION
# =========================================================

def is_non_answer(answer):

    a = normalize_text(
        answer
    )

    patterns = [

        r"\bthe source does not",
        r"\bsource does not",
        r"\bthe source doesn't",
        r"\bsource doesn't",

        r"\bthe text does not",
        r"\btext does not",
        r"\bthe text doesn't",

        r"\bthe document does not",
        r"\bdocument does not",
        r"\bthe document doesn't",

        r"\bnot mentioned in the source",
        r"\bnot provided in the source",
        r"\bnot specified in the source",
        r"\bnot stated in the source",

        r"\bnot available in the source",
        r"\bnot given in the source",

        r"\bthe source contains no information",
        r"\bthere is no information in the source",

        r"\bthe provided text does not",
        r"\bthe provided text doesn't",

        r"\bthe passage does not",
        r"\bpassage does not"
    ]

    for pattern in patterns:

        if re.search(
            pattern,
            a
        ):

            return True

    return False


# =========================================================
# WEAK QUESTION DETECTION
# =========================================================

def is_weak_question(question):

    q = normalize_text(
        question
    )

    words = q.split()

    # Too short
    if len(words) < 3:

        return True

    # Questions that are usually too generic
    generic_patterns = [

        r"^what is this\??$",
        r"^what is it\??$",
        r"^tell me about this\??$",
        r"^what does it say\??$",
        r"^what is mentioned\??$",
        r"^what information is given\??$",
        r"^what information is provided\??$"
    ]

    for pattern in generic_patterns:

        if re.search(
            pattern,
            q
        ):

            return True

    return False


# =========================================================
# WEAK ANSWER DETECTION
# =========================================================

def is_weak_answer(answer):

    a = normalize_text(
        answer
    )

    words = a.split()

    if len(words) == 0:
        return True

    # Single meaningless token
    if len(words) == 1:

        # Allow numerical/unit answers such as:
        # 120
        # 175 t ha
        # March
        # Co 86032

        if not re.search(
            r"\d|[a-z]{2,}",
            a
        ):
            return True

    return False


# =========================================================
# LOAD RAW DATA
# =========================================================

print()
print("=" * 75)
print("SFT DATASET QUALITY CLEANER V2")
print("=" * 75)

print(
    f"Input file: {INPUT_FILE}"
)


if not os.path.exists(
    INPUT_FILE
):

    raise FileNotFoundError(
        f"\nInput file not found:\n{INPUT_FILE}\n\n"
        "Run the Q&A generation script first."
    )


# =========================================================
# READ JSONL
# =========================================================

records = []


with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as f:

    for line_number, line in enumerate(
        f,
        start=1
    ):

        line = line.strip()

        if not line:
            continue

        stats[
            "input_records"
        ] += 1

        try:

            record = json.loads(
                line
            )

        except json.JSONDecodeError:

            stats[
                "malformed_json"
            ] += 1

            print(
                f"WARNING: malformed JSON "
                f"at line {line_number}"
            )

            continue

        records.append(
            record
        )


print(
    f"Loaded records: {len(records)}"
)


# =========================================================
# CLEAN
# =========================================================

clean_records = []

rejected_records = []

seen_questions = set()

seen_qa_pairs = set()

accepted_questions = []


for record_index, record in enumerate(
    records,
    start=1
):

    # =====================================================
    # VALIDATE RECORD
    # =====================================================

    if not isinstance(
        record,
        dict
    ):

        stats[
            "missing_question"
        ] += 1

        rejected_records.append(
            {
                "reason":
                    "record_not_object",

                "record":
                    record
            }
        )

        continue


    question = record.get(
        "question"
    )

    answer = record.get(
        "answer"
    )


    # =====================================================
    # QUESTION
    # =====================================================

    if question is None:

        stats[
            "missing_question"
        ] += 1

        rejected_records.append(
            {
                "reason":
                    "missing_question",

                "record":
                    record
            }
        )

        continue


    if not isinstance(
        question,
        str
    ):

        stats[
            "missing_question"
        ] += 1

        rejected_records.append(
            {
                "reason":
                    "question_not_string",

                "record":
                    record
            }
        )

        continue


    question = question.strip()


    if not question:

        stats[
            "empty_question"
        ] += 1

        rejected_records.append(
            {
                "reason":
                    "empty_question",

                "record":
                    record
            }
        )

        continue


    # =====================================================
    # ANSWER
    # =====================================================

    if answer is None:

        stats[
            "missing_answer"
        ] += 1

        rejected_records.append(
            {
                "reason":
                    "missing_answer",

                "record":
                    record
            }
        )

        continue


    if not isinstance(
        answer,
        str
    ):

        stats[
            "missing_answer"
        ] += 1

        rejected_records.append(
            {
                "reason":
                    "answer_not_string",

                "record":
                    record
            }
        )

        continue


    answer = answer.strip()


    if not answer:

        stats[
            "empty_answer"
        ] += 1

        rejected_records.append(
            {
                "reason":
                    "empty_answer",

                "record":
                    record
            }
        )

        continue


    # =====================================================
    # WEAK QUESTION
    # =====================================================

    if is_weak_question(
        question
    ):

        stats[
            "weak_question"
        ] += 1

        rejected_records.append(
            {
                "reason":
                    "weak_question",

                "record":
                    record
            }
        )

        continue


    # =====================================================
    # WEAK ANSWER
    # =====================================================

    if is_weak_answer(
        answer
    ):

        stats[
            "weak_answer"
        ] += 1

        rejected_records.append(
            {
                "reason":
                    "weak_answer",

                "record":
                    record
            }
        )

        continue


    # =====================================================
    # METADATA / DOCUMENT FILTER
    # =====================================================

    question_type = classify_question(
        question
    )


    if question_type == "metadata":

        stats[
            "metadata_question"
        ] += 1

        rejected_records.append(
            {
                "reason":
                    "metadata_question",

                "record":
                    record
            }
        )

        continue


    if question_type == "document":

        stats[
            "document_question"
        ] += 1

        rejected_records.append(
            {
                "reason":
                    "document_question",

                "record":
                    record
            }
        )

        continue


    # =====================================================
    # NON-ANSWER
    # =====================================================

    if is_non_answer(
        answer
    ):

        stats[
            "non_answer"
        ] += 1

        rejected_records.append(
            {
                "reason":
                    "non_answer",

                "record":
                    record
            }
        )

        continue


    # =====================================================
    # NORMALIZED VALUES
    # =====================================================

    normalized_question = normalize_text(
        question
    )

    normalized_answer = normalize_text(
        answer
    )


    # =====================================================
    # EXACT Q&A DUPLICATE
    # =====================================================

    qa_key = (
        normalized_question,
        normalized_answer
    )


    if qa_key in seen_qa_pairs:

        stats[
            "exact_duplicate"
        ] += 1

        rejected_records.append(
            {
                "reason":
                    "exact_duplicate_q_and_a",

                "record":
                    record
            }
        )

        continue


    # =====================================================
    # EXACT QUESTION DUPLICATE
    # =====================================================

    if normalized_question in seen_questions:

        stats[
            "exact_duplicate"
        ] += 1

        rejected_records.append(
            {
                "reason":
                    "exact_duplicate_question",

                "record":
                    record
            }
        )

        continue


    # =====================================================
    # NEAR DUPLICATE
    # =====================================================

    duplicate_found = False

    duplicate_match = None

    for existing_question in accepted_questions:

        similarity = question_similarity(
            question,
            existing_question
        )

        if similarity >= NEAR_DUPLICATE_THRESHOLD:

            duplicate_found = True

            duplicate_match = (
                existing_question
            )

            break


    if duplicate_found:

        stats[
            "near_duplicate"
        ] += 1

        rejected_records.append(
            {
                "reason":
                    "near_duplicate_question",

                "similar_to":
                    duplicate_match,

                "record":
                    record
            }
        )

        continue


    # =====================================================
    # ACCEPT
    # =====================================================

    cleaned_record = {

        "question":
            question,

        "answer":
            answer,

        "metadata":
            record.get(
                "metadata",
                {}
            )
    }


    clean_records.append(
        cleaned_record
    )

    seen_questions.add(
        normalized_question
    )

    seen_qa_pairs.add(
        qa_key
    )

    accepted_questions.append(
        question
    )


# =========================================================
# UPDATE STATS
# =========================================================

stats[
    "accepted_records"
] = len(
    clean_records
)

stats[
    "rejected_records"
] = len(
    rejected_records
)


# =========================================================
# SAVE CLEAN MASTER DATASET
# =========================================================

with open(
    CLEAN_FILE,
    "w",
    encoding="utf-8"
) as f:

    for record in clean_records:

        f.write(
            json.dumps(
                record,
                ensure_ascii=False
            ) + "\n"
        )


# =========================================================
# SHUFFLE
# =========================================================

random.seed(
    RANDOM_SEED
)

random.shuffle(
    clean_records
)


# =========================================================
# TRAIN / VALIDATION SPLIT
# =========================================================

total = len(
    clean_records
)

validation_count = int(
    total *
    VALIDATION_RATIO
)


if total >= 10 and validation_count < 1:

    validation_count = 1


validation_records = clean_records[
    :validation_count
]

train_records = clean_records[
    validation_count:
]


stats[
    "train_records"
] = len(
    train_records
)

stats[
    "validation_records"
] = len(
    validation_records
)


# =========================================================
# SAVE TRAINING DATA
# =========================================================

with open(
    TRAIN_FILE,
    "w",
    encoding="utf-8"
) as f:

    for record in train_records:

        f.write(
            json.dumps(
                record,
                ensure_ascii=False
            ) + "\n"
        )


# =========================================================
# SAVE VALIDATION DATA
# =========================================================

with open(
    VALIDATION_FILE,
    "w",
    encoding="utf-8"
) as f:

    for record in validation_records:

        f.write(
            json.dumps(
                record,
                ensure_ascii=False
            ) + "\n"
        )


# =========================================================
# SAVE REJECTED DATA
# =========================================================

with open(
    REJECTED_FILE,
    "w",
    encoding="utf-8"
) as f:

    for item in rejected_records:

        f.write(
            json.dumps(
                item,
                ensure_ascii=False
            ) + "\n"
        )


# =========================================================
# SAVE REPORT
# =========================================================

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        stats,
        f,
        indent=2,
        ensure_ascii=False
    )


# =========================================================
# FINAL REPORT
# =========================================================

print()
print("=" * 75)

print(
    "CLEANING COMPLETED"
)

print("=" * 75)

print(
    f"Input records              : "
    f"{stats['input_records']}"
)

print(
    f"Accepted records           : "
    f"{stats['accepted_records']}"
)

print(
    f"Rejected records           : "
    f"{stats['rejected_records']}"
)

print()
print("REJECTION BREAKDOWN")
print("-" * 75)

print(
    f"Malformed JSON             : "
    f"{stats['malformed_json']}"
)

print(
    f"Missing question           : "
    f"{stats['missing_question']}"
)

print(
    f"Missing answer             : "
    f"{stats['missing_answer']}"
)

print(
    f"Empty question             : "
    f"{stats['empty_question']}"
)

print(
    f"Empty answer               : "
    f"{stats['empty_answer']}"
)

print(
    f"Metadata questions         : "
    f"{stats['metadata_question']}"
)

print(
    f"Document questions         : "
    f"{stats['document_question']}"
)

print(
    f"Non-answer responses       : "
    f"{stats['non_answer']}"
)

print(
    f"Weak questions             : "
    f"{stats['weak_question']}"
)

print(
    f"Weak answers               : "
    f"{stats['weak_answer']}"
)

print(
    f"Exact duplicates           : "
    f"{stats['exact_duplicate']}"
)

print(
    f"Near duplicates            : "
    f"{stats['near_duplicate']}"
)

print()
print("FINAL SPLIT")
print("-" * 75)

print(
    f"Training records           : "
    f"{stats['train_records']}"
)

print(
    f"Validation records         : "
    f"{stats['validation_records']}"
)

print()
print("FILES")
print("-" * 75)

print(
    f"Clean master               : "
    f"{CLEAN_FILE}"
)

print(
    f"Training                   : "
    f"{TRAIN_FILE}"
)

print(
    f"Validation                 : "
    f"{VALIDATION_FILE}"
)

print(
    f"Rejected                   : "
    f"{REJECTED_FILE}"
)

print(
    f"Report                     : "
    f"{REPORT_FILE}"
)

print("=" * 75)