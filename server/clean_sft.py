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
    "clean_sft.jsonl"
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
    "rejected_sft.jsonl"
)

REPORT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "cleaning_report.json"
)


# ---------------------------------------------------------
# TRAIN / VALIDATION SPLIT
# ---------------------------------------------------------

VALIDATION_RATIO = 0.10

RANDOM_SEED = 42


# ---------------------------------------------------------
# NEAR-DUPLICATE THRESHOLD
# ---------------------------------------------------------

# 0.90 means questions with approximately 90%+
# similarity are considered duplicates.
#
# Don't make this too low because two legitimate
# agricultural questions can sometimes be similar.
# ---------------------------------------------------------

NEAR_DUPLICATE_THRESHOLD = 0.90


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

    "valid_records": 0,

    "accepted_records": 0,

    "rejected_records": 0,

    "malformed_json": 0,

    "missing_question": 0,

    "missing_answer": 0,

    "empty_question": 0,

    "empty_answer": 0,

    "too_short_question": 0,

    "too_short_answer": 0,

    "metadata_questions": 0,

    "non_answer_answers": 0,

    "duplicate_questions": 0,

    "near_duplicate_questions": 0,

    "duplicate_question_answer": 0,

    "train_records": 0,

    "validation_records": 0
}


# =========================================================
# NORMALIZATION
# =========================================================

def normalize_text(text):

    if not isinstance(
        text,
        str
    ):
        return ""

    text = text.lower()

    # Remove URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # Normalize punctuation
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
# TOKENIZE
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
# QUESTION METADATA FILTER
# =========================================================

def is_metadata_question(question):

    q = normalize_text(
        question
    )

    patterns = [

        # ---------------------------------------------
        # Authors
        # ---------------------------------------------

        r"\bwho is the author",
        r"\bwho are the authors",
        r"\bwho wrote",
        r"\bauthor of the",
        r"\bauthors of the",

        # ---------------------------------------------
        # Publication
        # ---------------------------------------------

        r"\bwhen was .* published",
        r"\bwhen was .* printed",
        r"\bpublication date",
        r"\bprinting date",
        r"\bpublished in",

        # ---------------------------------------------
        # Publisher
        # ---------------------------------------------

        r"\bwho is the publisher",
        r"\bwho are the publishers",
        r"\bpublisher",
        r"\btelephone number",
        r"\bphone number",
        r"\bcontact number",
        r"\bcontact information",

        # ---------------------------------------------
        # Copyright
        # ---------------------------------------------

        r"\bcopyright",
        r"\bisbn",
        r"\bedition",
        r"\bprinted by",

        # ---------------------------------------------
        # Acknowledgements
        # ---------------------------------------------

        r"\bwho is thanked",
        r"\bwho were thanked",
        r"\backnowledg",

        # ---------------------------------------------
        # Document information
        # ---------------------------------------------

        r"\bwhat is the title",
        r"\bwhat is the name of the book",
        r"\bwhat is the name of this document",
        r"\bwhat is this document about",
        r"\bwhat is the document number",

        # ---------------------------------------------
        # Institutional information
        # ---------------------------------------------

        r"\bwhich institution published",
        r"\bwhich organization published"
    ]

    for pattern in patterns:

        if re.search(
            pattern,
            q
        ):

            return True

    return False


# =========================================================
# NON-ANSWER FILTER
# =========================================================

def is_non_answer(answer):

    a = normalize_text(
        answer
    )

    if not a:
        return True

    # Answers indicating that the source doesn't
    # actually contain the requested information.

    patterns = [

        r"\bthe source does not",
        r"\bsource does not",
        r"\bthe source does not provide",
        r"\bsource does not provide",
        r"\bthe source does not mention",
        r"\bsource does not mention",
        r"\bthe text does not",
        r"\btext does not provide",
        r"\bnot mentioned in the source",
        r"\bnot provided in the source",
        r"\bnot specified in the source",
        r"\bnot stated in the source",
        r"\bthe document does not",
        r"\bdocument does not provide",
        r"\binformation is not provided",
        r"\binformation is not available",
        r"\bnot available in the source",
        r"\bnot given in the source",
        r"\bthe source contains no information",
        r"\bthere is no information in the source"
    ]

    for pattern in patterns:

        if re.search(
            pattern,
            a
        ):

            return True

    return False


# =========================================================
# CHECK TOO SHORT
# =========================================================

def is_too_short_question(question):

    normalized = normalize_text(
        question
    )

    # At least two words
    if len(
        normalized.split()
    ) < 2:

        return True

    return False


def is_too_short_answer(answer):

    normalized = normalize_text(
        answer
    )

    # Empty or one token is almost always useless.
    #
    # We intentionally allow short answers such as:
    # "Co 86032"
    # "120 cm"
    # "March"
    #
    # Therefore only reject truly tiny answers.

    if len(
        normalized
    ) < 2:

        return True

    return False


# =========================================================
# QUESTION SIMILARITY
# =========================================================

def question_similarity(
    question1,
    question2
):

    q1 = normalize_text(
        question1
    )

    q2 = normalize_text(
        question2
    )

    if not q1 or not q2:
        return 0.0

    # Character-level similarity
    ratio = SequenceMatcher(
        None,
        q1,
        q2
    ).ratio()

    # Token similarity
    tokens1 = get_tokens(
        q1
    )

    tokens2 = get_tokens(
        q2
    )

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

    # Weighted similarity
    return (
        0.6 * ratio
        +
        0.4 * token_similarity
    )


# =========================================================
# DUPLICATE CHECK
# =========================================================

def is_near_duplicate(
    question,
    existing_questions
):

    for existing in existing_questions:

        similarity = question_similarity(
            question,
            existing
        )

        if similarity >= NEAR_DUPLICATE_THRESHOLD:

            return True

    return False


# =========================================================
# LOAD RAW DATASET
# =========================================================

print()
print("=" * 70)

print(
    "SFT DATASET CLEANING"
)

print("=" * 70)

print(
    f"Input: {INPUT_FILE}"
)

if not os.path.exists(
    INPUT_FILE
):

    raise FileNotFoundError(
        f"\nInput file not found:\n{INPUT_FILE}\n\n"
        "Generate the raw SFT dataset first."
    )


# =========================================================
# READ DATA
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
                f"WARNING: Invalid JSON "
                f"on line {line_number}"
            )

            continue

        records.append(
            record
        )


print(
    f"Loaded records: {len(records)}"
)


# =========================================================
# CLEAN RECORDS
# =========================================================

clean_records = []

rejected_records = []

seen_question_answers = set()

seen_questions = []


for index, record in enumerate(
    records,
    start=1
):

    # =====================================================
    # VALIDATE OBJECT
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
                "reason": "record_is_not_object",
                "record": record
            }
        )

        continue


    # =====================================================
    # GET QUESTION / ANSWER
    # =====================================================

    question = record.get(
        "question"
    )

    answer = record.get(
        "answer"
    )


    # =====================================================
    # QUESTION CHECK
    # =====================================================

    if question is None:

        stats[
            "missing_question"
        ] += 1

        rejected_records.append(
            {
                "reason": "missing_question",
                "record": record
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
                "reason": "question_not_string",
                "record": record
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
                "reason": "empty_question",
                "record": record
            }
        )

        continue


    # =====================================================
    # ANSWER CHECK
    # =====================================================

    if answer is None:

        stats[
            "missing_answer"
        ] += 1

        rejected_records.append(
            {
                "reason": "missing_answer",
                "record": record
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
                "reason": "answer_not_string",
                "record": record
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
                "reason": "empty_answer",
                "record": record
            }
        )

        continue


    # =====================================================
    # LENGTH CHECKS
    # =====================================================

    if is_too_short_question(
        question
    ):

        stats[
            "too_short_question"
        ] += 1

        rejected_records.append(
            {
                "reason": "too_short_question",
                "record": record
            }
        )

        continue


    if is_too_short_answer(
        answer
    ):

        stats[
            "too_short_answer"
        ] += 1

        rejected_records.append(
            {
                "reason": "too_short_answer",
                "record": record
            }
        )

        continue


    # =====================================================
    # METADATA FILTER
    # =====================================================

    if is_metadata_question(
        question
    ):

        stats[
            "metadata_questions"
        ] += 1

        rejected_records.append(
            {
                "reason": "metadata_question",
                "record": record
            }
        )

        continue


    # =====================================================
    # NON-ANSWER FILTER
    # =====================================================

    if is_non_answer(
        answer
    ):

        stats[
            "non_answer_answers"
        ] += 1

        rejected_records.append(
            {
                "reason": "source_does_not_contain_answer",
                "record": record
            }
        )

        continue


    # =====================================================
    # NORMALIZED QUESTION
    # =====================================================

    normalized_question = normalize_text(
        question
    )

    normalized_answer = normalize_text(
        answer
    )


    # =====================================================
    # EXACT QUESTION + ANSWER DUPLICATE
    # =====================================================

    qa_key = (
        normalized_question,
        normalized_answer
    )

    if qa_key in seen_question_answers:

        stats[
            "duplicate_question_answer"
        ] += 1

        rejected_records.append(
            {
                "reason": "duplicate_question_answer",
                "record": record
            }
        )

        continue


    # =====================================================
    # EXACT QUESTION DUPLICATE
    # =====================================================

    exact_question_duplicate = False

    for existing_question in seen_questions:

        if normalized_question == existing_question:

            exact_question_duplicate = True

            break


    if exact_question_duplicate:

        stats[
            "duplicate_questions"
        ] += 1

        rejected_records.append(
            {
                "reason": "duplicate_question",
                "record": record
            }
        )

        continue


    # =====================================================
    # NEAR DUPLICATE
    # =====================================================

    if is_near_duplicate(
        question,
        seen_questions
    ):

        stats[
            "near_duplicate_questions"
        ] += 1

        rejected_records.append(
            {
                "reason": "near_duplicate_question",
                "record": record
            }
        )

        continue


    # =====================================================
    # ACCEPT
    # =====================================================

    cleaned_record = {

        "question": question,

        "answer": answer,

        "metadata": record.get(
            "metadata",
            {}
        )
    }


    clean_records.append(
        cleaned_record
    )

    seen_question_answers.add(
        qa_key
    )

    seen_questions.append(
        normalized_question
    )


stats[
    "valid_records"
] = len(records)

stats[
    "accepted_records"
] = len(clean_records)

stats[
    "rejected_records"
] = len(rejected_records)


# =========================================================
# SAVE CLEAN DATASET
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

# Make sure validation has at least one example
# when the dataset is large enough.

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
# SAVE TRAIN DATA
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
# SAVE REJECTED RECORDS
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
# PRINT REPORT
# =========================================================

print()
print("=" * 70)

print(
    "CLEANING COMPLETED"
)

print("=" * 70)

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
print("-" * 70)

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
    f"Too-short question        : "
    f"{stats['too_short_question']}"
)

print(
    f"Too-short answer          : "
    f"{stats['too_short_answer']}"
)

print(
    f"Metadata questions        : "
    f"{stats['metadata_questions']}"
)

print(
    f"Non-answer responses      : "
    f"{stats['non_answer_answers']}"
)

print(
    f"Exact duplicate questions : "
    f"{stats['duplicate_questions']}"
)

print(
    f"Near-duplicate questions  : "
    f"{stats['near_duplicate_questions']}"
)

print(
    f"Duplicate Q&A pairs       : "
    f"{stats['duplicate_question_answer']}"
)

print()
print("DATASET SPLIT")
print("-" * 70)

print(
    f"Training records           : "
    f"{stats['train_records']}"
)

print(
    f"Validation records         : "
    f"{stats['validation_records']}"
)

print()
print("OUTPUT FILES")
print("-" * 70)

print(
    f"Clean dataset              : "
    f"{CLEAN_FILE}"
)

print(
    f"Training dataset           : "
    f"{TRAIN_FILE}"
)

print(
    f"Validation dataset         : "
    f"{VALIDATION_FILE}"
)

print(
    f"Rejected records           : "
    f"{REJECTED_FILE}"
)

print(
    f"Cleaning report            : "
    f"{REPORT_FILE}"
)

print("=" * 70)