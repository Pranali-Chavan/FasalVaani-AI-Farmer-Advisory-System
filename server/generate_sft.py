import os
import json
import time

from dotenv import load_dotenv
from groq import Groq


# =========================================================
# CONFIGURATION
# =========================================================

INPUT_FILE = "classified/sft_candidates.json"

OUTPUT_FOLDER = "sft"
OUTPUT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "generated_sft.jsonl"
)

# Number of Q&A pairs to generate from each chunk
QUESTIONS_PER_CHUNK = 3

# Testing:
# 5    = process first 5 chunks
# None = process all chunks
TEST_CHUNKS = 5

# Retry failed API requests
MAX_RETRIES = 3

# Delay between requests
REQUEST_DELAY = 1.0


# =========================================================
# LOAD ENVIRONMENT
# =========================================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise RuntimeError(
        "\nGROQ_API_KEY was not found.\n\n"
        "Create a .env file in your project folder:\n\n"
        "GROQ_API_KEY=your_groq_api_key\n"
    )


# =========================================================
# CREATE GROQ CLIENT
# =========================================================

client = Groq(
    api_key=api_key
)


# =========================================================
# FIND AVAILABLE MODEL
# =========================================================

def find_available_model():

    print("\nChecking Groq models available to your API key...")

    try:
        models = client.models.list()

    except Exception as e:
        raise RuntimeError(
            "\nCould not retrieve Groq models.\n"
            "Check your GROQ_API_KEY.\n\n"
            f"Error: {e}"
        )

    available_models = []

    for model in models.data:

        model_id = getattr(
            model,
            "id",
            None
        )

        if model_id:
            available_models.append(
                model_id
            )

    if not available_models:

        raise RuntimeError(
            "No Groq models are available for this API key."
        )

    print("\nAvailable models:")

    for model in available_models:
        print(
            f"  - {model}"
        )

    # Preferred models for this task
    preferred_models = [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
    ]

    for preferred in preferred_models:

        if preferred in available_models:

            print(
                f"\nSelected model: {preferred}"
            )

            return preferred

    # If none of the preferred models are available,
    # use the first model returned by Groq.

    selected_model = available_models[0]

    print(
        "\nPreferred models were not found."
    )

    print(
        f"Using available model: {selected_model}"
    )

    return selected_model


# =========================================================
# SELECT MODEL
# =========================================================

MODEL = find_available_model()


# =========================================================
# CREATE OUTPUT FOLDER
# =========================================================

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# =========================================================
# GENERATE Q&A FOR ONE CHUNK
# =========================================================

def generate_qa(chunk):

    source = str(
        chunk.get(
            "source",
            ""
        )
    )

    page = chunk.get(
        "page",
        ""
    )

    section = str(
        chunk.get(
            "section",
            ""
        )
    )

    text = str(
        chunk.get(
            "text",
            ""
        )
    )

    chunk_id = chunk.get(
        "id",
        "unknown"
    )

    if not text.strip():

        raise ValueError(
            f"Chunk {chunk_id} contains empty text."
        )

    prompt = f"""
You are generating supervised fine-tuning data for a
farmer-facing sugarcane agricultural assistant.

Your job is to create realistic farmer questions and
source-grounded answers.

You MUST use ONLY the SOURCE TEXT provided below.

=========================================================
SOURCE INFORMATION
=========================================================

Source: {source}
Page: {page}
Section: {section}

=========================================================
SOURCE TEXT
=========================================================

{text}

=========================================================
TASK
=========================================================

Generate exactly {QUESTIONS_PER_CHUNK} different
question-answer pairs from the SOURCE TEXT.

The questions should represent realistic questions
that a farmer might ask about the information in
the source.

Questions can be:

- English
- Marathi
- Natural Marathi-English mixed language

The answer must remain completely faithful to the
SOURCE TEXT.


=========================================================
STRICT SOURCE-GROUNDING RULES
=========================================================

1. Every answer MUST be supported by the SOURCE TEXT.

2. Do NOT use outside knowledge.

3. Do NOT invent agricultural information.

4. Do NOT add recommendations that are not in the source.

5. Do NOT change numerical values.

6. Do NOT change units.

7. Do NOT change quantities.

8. Do NOT change ranges.

9. Do NOT change dates.

10. Do NOT change timings.

11. Do NOT change crop varieties.

12. Do NOT change doses.

13. Do NOT change conditions.

14. Preserve important conditions.

15. Preserve exceptions.

16. Do NOT infer missing information.

17. Do NOT calculate new recommendations.

18. Do NOT convert units.

19. Do NOT combine information from outside the source.

20. Questions must be meaningfully different.

21. Do not generate three questions asking exactly
    the same thing in different words.

22. At least one question should sound natural or
    conversational when the source allows it.

23. Answers should be concise but complete.

24. Do not mention AI.

25. Do not mention the dataset.

26. Do not mention these instructions.

27. If the source contains a table, preserve the
    relationship between values.

28. If the source contains a list, preserve the
    relationship between the list items.

29. Do not add facts that are not present in the
    SOURCE TEXT.

30. If the source does not contain enough information
    for a valid question, do not invent information.


=========================================================
OUTPUT FORMAT
=========================================================

Return ONLY valid JSON.

Use exactly this structure:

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

Do NOT use Markdown.

Do NOT use ```json.

Do NOT add explanations.

Return ONLY the JSON object.
"""

    # =====================================================
    # RETRY API REQUEST
    # =====================================================

    for attempt in range(
        1,
        MAX_RETRIES + 1
    ):

        try:

            response = client.chat.completions.create(

                model=MODEL,

                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a strict source-grounded "
                            "agricultural dataset generator. "
                            "Use ONLY the supplied source text. "
                            "Never invent agricultural facts. "
                            "Return valid JSON only."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],

                response_format={
                    "type": "json_object"
                },

                temperature=0.2,

                max_completion_tokens=2000
            )

            # =================================================
            # GET RESPONSE
            # =================================================

            if not response.choices:

                raise ValueError(
                    "Groq returned no choices."
                )

            content = response.choices[
                0
            ].message.content

            if not content:

                raise ValueError(
                    "Groq returned an empty response."
                )

            # =================================================
            # PARSE JSON
            # =================================================

            try:

                result = json.loads(
                    content
                )

            except json.JSONDecodeError as e:

                raise ValueError(
                    "Groq returned invalid JSON.\n"
                    f"JSON error: {e}\n"
                    f"Response: {content}"
                )

            # =================================================
            # VALIDATE RESULT
            # =================================================

            if not isinstance(
                result,
                dict
            ):

                raise ValueError(
                    "Response is not a JSON object."
                )

            if "examples" not in result:

                raise ValueError(
                    "Response does not contain 'examples'."
                )

            examples = result["examples"]

            if not isinstance(
                examples,
                list
            ):

                raise ValueError(
                    "'examples' is not a list."
                )

            # =================================================
            # VALIDATE EACH Q&A
            # =================================================

            valid_examples = []

            for example in examples:

                if not isinstance(
                    example,
                    dict
                ):
                    continue

                question = example.get(
                    "question"
                )

                answer = example.get(
                    "answer"
                )

                if not isinstance(
                    question,
                    str
                ):
                    continue

                if not isinstance(
                    answer,
                    str
                ):
                    continue

                question = question.strip()
                answer = answer.strip()

                if not question:
                    continue

                if not answer:
                    continue

                valid_examples.append(
                    {
                        "question": question,
                        "answer": answer
                    }
                )

            # =================================================
            # CHECK VALID EXAMPLES
            # =================================================

            if not valid_examples:

                raise ValueError(
                    "No valid Q&A pairs were generated."
                )

            return valid_examples

        except Exception as e:

            print(
                f"    Attempt "
                f"{attempt}/{MAX_RETRIES} failed:"
            )

            print(
                f"    {e}"
            )

            if attempt < MAX_RETRIES:

                wait_time = attempt * 2

                print(
                    f"    Retrying in "
                    f"{wait_time} seconds..."
                )

                time.sleep(
                    wait_time
                )

            else:

                raise


# =========================================================
# LOAD SFT CANDIDATES
# =========================================================

print(
    "\nLoading SFT candidate chunks..."
)

if not os.path.exists(
    INPUT_FILE
):

    raise FileNotFoundError(
        f"\nInput file does not exist:\n"
        f"{INPUT_FILE}\n"
    )

with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as f:

    all_chunks = json.load(f)


# =========================================================
# VALIDATE INPUT
# =========================================================

if not isinstance(
    all_chunks,
    list
):

    raise ValueError(
        "sft_candidates.json must contain a JSON list."
    )

if len(all_chunks) == 0:

    raise ValueError(
        "sft_candidates.json contains zero chunks."
    )


# =========================================================
# SELECT CHUNKS
# =========================================================

if TEST_CHUNKS is None:

    chunks = all_chunks

else:

    chunks = all_chunks[
        :TEST_CHUNKS
    ]


# =========================================================
# PRINT CONFIGURATION
# =========================================================

print()
print("=" * 65)
print("SFT Q&A DATASET GENERATION")
print("=" * 65)

print(
    f"Total chunks available : {len(all_chunks)}"
)

print(
    f"Chunks to process      : {len(chunks)}"
)

print(
    f"Q&A pairs per chunk    : {QUESTIONS_PER_CHUNK}"
)

print(
    f"Maximum examples       : "
    f"{len(chunks) * QUESTIONS_PER_CHUNK}"
)

print(
    f"Model                  : {MODEL}"
)

print(
    f"Output file            : {OUTPUT_FILE}"
)

print("=" * 65)


# =========================================================
# GENERATE DATASET
# =========================================================

total_examples = 0
successful_chunks = 0
failed_chunks = 0


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as output:

    for index, chunk in enumerate(
        chunks,
        start=1
    ):

        chunk_id = chunk.get(
            "id",
            f"chunk_{index}"
        )

        source = chunk.get(
            "source",
            "Unknown source"
        )

        page = chunk.get(
            "page",
            "Unknown page"
        )

        section = chunk.get(
            "section",
            "Unknown section"
        )

        print()
        print(
            f"[{index}/{len(chunks)}] "
            f"{source} | "
            f"Page {page} | "
            f"{section}"
        )

        try:

            # =================================================
            # GENERATE Q&A
            # =================================================

            examples = generate_qa(
                chunk
            )

            # =================================================
            # LIMIT NUMBER OF EXAMPLES
            # =================================================

            if len(examples) > QUESTIONS_PER_CHUNK:

                examples = examples[
                    :QUESTIONS_PER_CHUNK
                ]

            print(
                f"    Generated: "
                f"{len(examples)} Q&A pairs"
            )

            if len(examples) < QUESTIONS_PER_CHUNK:

                print(
                    f"    WARNING: Expected "
                    f"{QUESTIONS_PER_CHUNK}, "
                    f"received {len(examples)}"
                )

            # =================================================
            # WRITE Q&A RECORDS
            # =================================================

            for example in examples:

                record = {
                    "question": example[
                        "question"
                    ],

                    "answer": example[
                        "answer"
                    ],

                    "metadata": {
                        "source": source,

                        "page": page,

                        "section": section,

                        "chunk_id": chunk_id,

                        "topic": chunk.get(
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

                # Write immediately to disk
                output.flush()

                total_examples += 1

            successful_chunks += 1

        except Exception as e:

            failed_chunks += 1

            print()
            print(
                f"    ERROR on {chunk_id}"
            )

            print(
                f"    {type(e).__name__}: {e}"
            )

            continue

        # =====================================================
        # DELAY
        # =====================================================

        time.sleep(
            REQUEST_DELAY
        )


# =========================================================
# FINAL REPORT
# =========================================================

print()
print("=" * 65)
print("SFT GENERATION COMPLETED")
print("=" * 65)

print(
    f"Total chunks available : {len(all_chunks)}"
)

print(
    f"Chunks processed       : {len(chunks)}"
)

print(
    f"Successful chunks      : {successful_chunks}"
)

print(
    f"Failed chunks          : {failed_chunks}"
)

print(
    f"Generated Q&A pairs    : {total_examples}"
)

print(
    f"Saved to               : {OUTPUT_FILE}"
)

print("=" * 65)