import os
import json
import time
import re

from dotenv import load_dotenv
from google import genai


# =========================================================
# CONFIGURATION
# =========================================================

INPUT_FILE = "classified/sft_candidates.json"

OUTPUT_FOLDER = "sft"

OUTPUT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "generated_sft.jsonl"
)


# =========================================================
# START / END CHUNK
# =========================================================

# IMPORTANT:
#
# 37 means the 37th ITEM in sft_candidates.json.
#
# It does NOT mean:
#
# chunk_000037
#
START_CHUNK_NUMBER = 37

# None = process until the last chunk
END_CHUNK_NUMBER = None


# =========================================================
# Q&A SETTINGS
# =========================================================

# Maximum number of Q&A pairs for each chunk.
#
# 12 Q&A/chunk × 451 chunks
# = up to 5412 Q&A pairs.
#
MAX_QA_PER_CHUNK = 12


# Number of Q&A generated in one API request.
#
# Keep this small to reduce malformed JSON.
QA_PER_REQUEST = 3


# =========================================================
# GEMINI SETTINGS
# =========================================================

MODEL = "gemini-3.5-flash-lite"

TEMPERATURE = 0.3

MAX_OUTPUT_TOKENS = 1200

MAX_RETRIES = 3

REQUEST_DELAY = 2.0


# =========================================================
# LOAD ENVIRONMENT
# =========================================================

load_dotenv()

api_key = os.getenv(
    "GEMINI_API_KEY"
)

if not api_key:

    raise RuntimeError(
        "\n"
        "GEMINI_API_KEY was not found.\n\n"
        "Create a .env file containing:\n\n"
        "GEMINI_API_KEY=your_api_key_here\n"
    )


# =========================================================
# CREATE GEMINI CLIENT
# =========================================================

client = genai.Client(
    api_key=api_key
)


# =========================================================
# CREATE OUTPUT DIRECTORY
# =========================================================

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# =========================================================
# JSON SCHEMA
# =========================================================

QA_SCHEMA = {
    "type": "object",

    "properties": {

        "examples": {

            "type": "array",

            "items": {

                "type": "object",

                "properties": {

                    "question": {
                        "type": "string"
                    },

                    "answer": {
                        "type": "string"
                    }
                },

                "required": [
                    "question",
                    "answer"
                ]
            }
        }
    },

    "required": [
        "examples"
    ]
}


# =========================================================
# NORMALIZE TEXT
# =========================================================

def normalize_text(text):

    text = str(text).lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# =========================================================
# FILTER IRRELEVANT QUESTIONS
# =========================================================

def is_irrelevant_question(question):

    q = normalize_text(
        question
    )

    blocked_patterns = [

        # -------------------------------------------------
        # AUTHOR / PUBLICATION
        # -------------------------------------------------

        r"\bwho (is|are) the author",
        r"\bwho wrote",
        r"\bauthors? of the",
        r"\bpublication date",
        r"\bprinting date",
        r"\bwhen was .* published",
        r"\bwhen was .* printed",

        # -------------------------------------------------
        # PUBLISHER / CONTACT
        # -------------------------------------------------

        r"\bwho (is|are) the publisher",
        r"\bpublisher",
        r"\btelephone number",
        r"\bphone number",
        r"\bcontact number",

        # -------------------------------------------------
        # DOCUMENT INFORMATION
        # -------------------------------------------------

        r"\bcopyright",
        r"\bisbn",
        r"\bedition",
        r"\bprinted by",
        r"\bdocument title",
        r"\btitle of the document",

        # -------------------------------------------------
        # ACKNOWLEDGEMENTS
        # -------------------------------------------------

        r"\bwho is thanked",
        r"\bwho were thanked",
        r"\backnowledg"
    ]


    for pattern in blocked_patterns:

        if re.search(
            pattern,
            q
        ):

            return True


    return False


# =========================================================
# DEDUPLICATE EXAMPLES
# =========================================================

def remove_duplicates(
    examples
):

    unique = []

    seen = set()


    for example in examples:

        if not isinstance(
            example,
            dict
        ):

            continue


        question = str(
            example.get(
                "question",
                ""
            )
        ).strip()


        answer = str(
            example.get(
                "answer",
                ""
            )
        ).strip()


        if not question:

            continue


        if not answer:

            continue


        key = normalize_text(
            question
        )


        if key in seen:

            continue


        seen.add(
            key
        )


        unique.append(
            {
                "question": question,
                "answer": answer
            }
        )


    return unique


# =========================================================
# READ ALREADY PROCESSED CHUNKS
# =========================================================

def get_processed_chunks():

    processed = set()


    if not os.path.exists(
        OUTPUT_FILE
    ):

        print()
        print(
            "No existing output file found."
        )

        return processed


    print()
    print(
        "Existing output found."
    )

    print(
        "Reading processed chunk IDs..."
    )


    with open(
        OUTPUT_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            line = line.strip()


            if not line:

                continue


            try:

                record = json.loads(
                    line
                )


                metadata = record.get(
                    "metadata",
                    {}
                )


                chunk_id = metadata.get(
                    "chunk_id"
                )


                if chunk_id:

                    processed.add(
                        str(chunk_id)
                    )


            except json.JSONDecodeError:

                # Ignore malformed old lines
                continue


    print(
        f"Already processed chunks: "
        f"{len(processed)}"
    )


    return processed


# =========================================================
# EXTRACT GEMINI ERROR TEXT
# =========================================================

def get_error_text(error):

    return str(
        error
    ).lower()


# =========================================================
# DETERMINE WHETHER ERROR IS PERMANENT
# =========================================================

def is_permanent_error(error):

    error_text = get_error_text(
        error
    )


    permanent_patterns = [

        "api key",
        "invalid api key",
        "authentication",
        "unauthenticated",
        "permission denied",
        "permission_denied",

        # Quota / billing
        "quota",
        "resource exhausted",
        "resource_exhausted",
        "rate limit",

        # Model unavailable
        "not found",
        "not_found",
        "model not found",
        "model is not available",
        "no longer available",

        # Invalid request
        "invalid argument",
        "invalid_argument"
    ]


    for pattern in permanent_patterns:

        if pattern in error_text:

            return True


    return False


# =========================================================
# GENERATE ONE BATCH
# =========================================================

def generate_batch(
    chunk,
    batch_number
):

    text = str(
        chunk.get(
            "text",
            ""
        )
    ).strip()


    # =====================================================
    # DIFFERENT QUESTION STYLES
    # =====================================================

    if batch_number == 1:

        style = """
Generate direct factual and practical farmer questions.

Focus on:
- what
- how
- important practices
- methods
- agricultural facts
"""


    elif batch_number == 2:

        style = """
Generate questions about:

- why
- when
- timing
- quantities
- doses
- spacing
- irrigation
- conditions
- methods
"""


    elif batch_number == 3:

        style = """
Generate realistic conversational farmer questions.

Examples:

"What should I know about...?"

"I am growing sugarcane. What does the source
say about...?"

"What does the source recommend when...?"
"""


    else:

        style = """
Generate natural Marathi or Marathi-English
mixed farmer questions.

Keep answers completely faithful to the source.
"""


    # =====================================================
    # PROMPT
    # =====================================================

    prompt = f"""
You are creating supervised fine-tuning data
for a farmer-facing sugarcane agricultural assistant.

Generate EXACTLY {QA_PER_REQUEST}
different question-answer pairs.

This is batch {batch_number}.

QUESTION STYLE:
{style}


=========================================================
SOURCE TEXT
=========================================================

{text}


=========================================================
STRICT SOURCE-GROUNDING RULES
=========================================================

1. Use ONLY the SOURCE TEXT.

2. Every answer MUST be directly supported
   by the SOURCE TEXT.

3. Do NOT use outside knowledge.

4. Do NOT invent agricultural recommendations.

5. Do NOT infer missing information.

6. Do NOT calculate new recommendations.

7. Do NOT combine information that is not
   connected in the source.

8. Preserve numerical values exactly.

9. Preserve units exactly.

10. Preserve quantities exactly.

11. Preserve ranges exactly.

12. Preserve dates exactly.

13. Preserve timings exactly.

14. Preserve doses exactly.

15. Preserve varieties exactly.

16. Preserve conditions exactly.

17. Preserve exceptions exactly.

18. Do NOT convert units.

19. Do NOT add facts not present in the source.

20. Questions must be meaningfully different.

21. Questions should be useful to a real farmer.

22. Questions may be:
    - English
    - Marathi
    - Marathi-English mixed

23. Answers must remain faithful to the
    SOURCE TEXT.

24. Do NOT create questions about:

    - authors
    - publishers
    - publication dates
    - printing dates
    - telephone numbers
    - contact information
    - copyright
    - ISBN
    - acknowledgements
    - document title

25. Prefer agricultural content over document
    metadata.

26. Do not repeat the same question using
    slightly different wording.

27. If the source contains only limited
    information, generate fewer useful questions
    rather than inventing information.

=========================================================
OUTPUT
=========================================================

Return exactly this JSON structure:

{{
    "examples": [
        {{
            "question": "Question 1",
            "answer": "Answer 1"
        }},
        {{
            "question": "Question 2",
            "answer": "Answer 2"
        }},
        {{
            "question": "Question 3",
            "answer": "Answer 3"
        }}
    ]
}}

Return JSON only.
No Markdown.
No explanation.
"""


    # =====================================================
    # RETRY LOOP
    # =====================================================

    for attempt in range(
        1,
        MAX_RETRIES + 1
    ):

        try:

            # =================================================
            # GEMINI INTERACTIONS API
            # =================================================

            interaction = client.interactions.create(

                model=MODEL,

                input=prompt,

                response_format={

                    "type": "text",

                    "mime_type": "application/json",

                    "schema": QA_SCHEMA
                }
            )


            # =================================================
            # GET TEXT
            # =================================================

            content = interaction.output_text


            if not content:

                raise RuntimeError(
                    "Gemini returned an empty response."
                )


            # =================================================
            # PARSE JSON
            # =================================================

            result = json.loads(
                content
            )


            examples = result.get(
                "examples",
                []
            )


            if not isinstance(
                examples,
                list
            ):

                raise ValueError(
                    "Invalid response: "
                    "'examples' is not a list."
                )


            # =================================================
            # VALIDATE
            # =================================================

            valid_examples = []


            for example in examples:

                if not isinstance(
                    example,
                    dict
                ):

                    continue


                question = str(
                    example.get(
                        "question",
                        ""
                    )
                ).strip()


                answer = str(
                    example.get(
                        "answer",
                        ""
                    )
                ).strip()


                if not question:

                    continue


                if not answer:

                    continue


                if is_irrelevant_question(
                    question
                ):

                    print(
                        "      Removed irrelevant question:"
                    )

                    print(
                        f"        {question}"
                    )

                    continue


                valid_examples.append(
                    {
                        "question": question,
                        "answer": answer
                    }
                )


            # =================================================
            # DEDUPLICATE
            # =================================================

            valid_examples = remove_duplicates(
                valid_examples
            )


            return valid_examples


        except Exception as e:

            print()
            print(
                f"      Attempt "
                f"{attempt}/{MAX_RETRIES} failed:"
            )

            print(
                f"      {type(e).__name__}: {e}"
            )


            # =================================================
            # DO NOT RETRY PERMANENT ERRORS
            # =================================================

            if is_permanent_error(
                e
            ):

                print()
                print(
                    "      This appears to be a "
                    "non-retryable API/model/quota error."
                )

                raise


            # =================================================
            # RETRY TEMPORARY ERRORS
            # =================================================

            if attempt < MAX_RETRIES:

                wait_time = (
                    attempt * 3
                )

                print(
                    f"      Waiting "
                    f"{wait_time}s..."
                )

                time.sleep(
                    wait_time
                )


    return []


# =========================================================
# GENERATE ALL Q&A FOR CHUNK
# =========================================================

def generate_chunk_qa(
    chunk
):

    all_examples = []

    used_questions = set()


    number_of_batches = (
        MAX_QA_PER_CHUNK //
        QA_PER_REQUEST
    )


    for batch_number in range(
        1,
        number_of_batches + 1
    ):

        print()
        print(
            f"      Batch "
            f"{batch_number}/"
            f"{number_of_batches}"
        )


        examples = generate_batch(
            chunk,
            batch_number
        )


        new_count = 0


        for example in examples:

            question = example[
                "question"
            ]

            answer = example[
                "answer"
            ]


            key = normalize_text(
                question
            )


            if key in used_questions:

                continue


            used_questions.add(
                key
            )


            all_examples.append(
                {
                    "question": question,
                    "answer": answer
                }
            )


            new_count += 1


        print(
            f"      Batch generated: "
            f"{new_count}"
        )


        print(
            f"      Total so far: "
            f"{len(all_examples)}"
        )


        if len(all_examples) >= MAX_QA_PER_CHUNK:

            break


        time.sleep(
            REQUEST_DELAY
        )


    return all_examples[
        :MAX_QA_PER_CHUNK
    ]


# =========================================================
# LOAD SOURCE CHUNKS
# =========================================================

print()
print(
    "Loading SFT candidate chunks..."
)


if not os.path.exists(
    INPUT_FILE
):

    raise FileNotFoundError(
        "\nInput file not found:\n"
        f"{INPUT_FILE}\n"
        "\nRun this script from the project root."
    )


with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as f:

    all_chunks = json.load(
        f
    )


if not isinstance(
    all_chunks,
    list
):

    raise ValueError(
        "sft_candidates.json must contain "
        "a JSON list."
    )


# =========================================================
# TOTAL CHUNKS
# =========================================================

total_chunks = len(
    all_chunks
)


print(
    f"Total chunks loaded: "
    f"{total_chunks}"
)


# =========================================================
# VALIDATE START
# =========================================================

if START_CHUNK_NUMBER < 1:

    raise ValueError(
        "START_CHUNK_NUMBER must be >= 1."
    )


if START_CHUNK_NUMBER > total_chunks:

    raise ValueError(
        f"START_CHUNK_NUMBER="
        f"{START_CHUNK_NUMBER}, but only "
        f"{total_chunks} chunks exist."
    )


# =========================================================
# CALCULATE START INDEX
# =========================================================

start_index = (
    START_CHUNK_NUMBER - 1
)


# =========================================================
# CALCULATE END INDEX
# =========================================================

if END_CHUNK_NUMBER is None:

    end_index = total_chunks

else:

    if END_CHUNK_NUMBER < START_CHUNK_NUMBER:

        raise ValueError(
            "END_CHUNK_NUMBER must be >= "
            "START_CHUNK_NUMBER."
        )


    end_index = min(
        END_CHUNK_NUMBER,
        total_chunks
    )


# =========================================================
# SELECT CHUNKS
# =========================================================

chunks = all_chunks[
    start_index:end_index
]


if not chunks:

    raise RuntimeError(
        "No chunks selected."
    )


# =========================================================
# GET ALREADY PROCESSED CHUNKS
# =========================================================

processed_chunks = get_processed_chunks()


# =========================================================
# DISPLAY CONFIGURATION
# =========================================================

print()
print("=" * 70)

print(
    "GEMINI FARMER-FOCUSED SFT GENERATION"
)

print("=" * 70)

print(
    f"Total chunks available : "
    f"{total_chunks}"
)

print(
    f"Starting item number   : "
    f"{START_CHUNK_NUMBER}"
)

print(
    f"Starting chunk ID      : "
    f"{chunks[0].get('id', 'unknown')}"
)

print(
    f"Ending item number     : "
    f"{END_CHUNK_NUMBER or total_chunks}"
)

print(
    f"Chunks selected        : "
    f"{len(chunks)}"
)

print(
    f"Maximum Q&A/chunk      : "
    f"{MAX_QA_PER_CHUNK}"
)

print(
    f"Q&A per API request    : "
    f"{QA_PER_REQUEST}"
)

print(
    f"API requests/chunk     : "
    f"{MAX_QA_PER_CHUNK // QA_PER_REQUEST}"
)

print(
    f"Model                  : "
    f"{MODEL}"
)

print(
    f"Output                 : "
    f"{OUTPUT_FILE}"
)

print(
    f"Previously processed   : "
    f"{len(processed_chunks)}"
)

print("=" * 70)


# =========================================================
# STATISTICS
# =========================================================

total_new_examples = 0

successful_chunks = 0

skipped_chunks = 0

failed_chunks = 0


# =========================================================
# OPEN OUTPUT FILE
# =========================================================

with open(
    OUTPUT_FILE,
    "a",
    encoding="utf-8"
) as output:


    # =====================================================
    # PROCESS CHUNKS
    # =====================================================

    for position, chunk in enumerate(
        chunks,
        start=START_CHUNK_NUMBER
    ):

        chunk_id = str(
            chunk.get(
                "id",
                f"chunk_{position}"
            )
        )


        # =================================================
        # DISPLAY CHUNK
        # =================================================

        print()
        print("-" * 70)

        print(
            f"[{position}/{total_chunks}]"
        )

        print(
            f"Chunk   : {chunk_id}"
        )

        print(
            f"Source  : "
            f"{chunk.get('source', '')}"
        )

        print(
            f"Page    : "
            f"{chunk.get('page', '')}"
        )

        print(
            f"Section : "
            f"{chunk.get('section', '')}"
        )

        print("-" * 70)


        # =================================================
        # SKIP EXISTING CHUNK
        # =================================================

        if chunk_id in processed_chunks:

            print(
                "    SKIPPED "
                "(already processed)"
            )

            skipped_chunks += 1

            continue


        # =================================================
        # GENERATE
        # =================================================

        try:

            examples = generate_chunk_qa(
                chunk
            )


            print()
            print(
                f"    FINAL: "
                f"{len(examples)} Q&A pairs"
            )


            # =================================================
            # SAVE EACH Q&A IMMEDIATELY
            # =================================================

            for example in examples:

                record = {

                    "question":
                        example["question"],

                    "answer":
                        example["answer"],

                    "metadata": {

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

                        "chunk_id":
                            chunk_id,

                        "topic":
                            chunk.get(
                                "topic",
                                ""
                            )
                    }
                }


                output.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )


                # Make sure data reaches disk immediately.
                output.flush()


                total_new_examples += 1


            # =================================================
            # MARK CHUNK AS PROCESSED
            # =================================================

            if len(examples) > 0:

                processed_chunks.add(
                    chunk_id
                )

                successful_chunks += 1

            else:

                failed_chunks += 1

                print(
                    "    No valid Q&A generated."
                )


        except KeyboardInterrupt:

            print()
            print(
                "Generation interrupted by user."
            )

            print(
                "Previously saved Q&A are safe."
            )

            break


        except Exception as e:

            failed_chunks += 1

            print()
            print(
                f"ERROR on {chunk_id}:"
            )

            print(
                f"{type(e).__name__}: {e}"
            )

            # Stop immediately for quota/model/key errors.
            # Do not continue wasting API requests.

            if is_permanent_error(
                e
            ):

                print()
                print(
                    "Stopping generation because "
                    "the API returned a non-retryable error."
                )

                break


        # =================================================
        # DELAY BETWEEN CHUNKS
        # =================================================

        time.sleep(
            REQUEST_DELAY
        )


# =========================================================
# FINAL REPORT
# =========================================================

print()
print("=" * 70)

print(
    "GENERATION COMPLETED"
)

print("=" * 70)

print(
    f"Total chunks available : "
    f"{total_chunks}"
)

print(
    f"Starting item number   : "
    f"{START_CHUNK_NUMBER}"
)

print(
    f"Chunks selected        : "
    f"{len(chunks)}"
)

print(
    f"Successful chunks      : "
    f"{successful_chunks}"
)

print(
    f"Skipped chunks         : "
    f"{skipped_chunks}"
)

print(
    f"Failed chunks          : "
    f"{failed_chunks}"
)

print(
    f"New Q&A pairs          : "
    f"{total_new_examples}"
)

print()
print(
    "Output file:"
)

print(
    OUTPUT_FILE
)

print("=" * 70)