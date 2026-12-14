
import re
import threading
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
    BitsAndBytesConfig,
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_ID = "google/gemma-4-12B-it"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ADAPTER_PATH = (
    PROJECT_ROOT
    / "qlora"
    / "output"
    / "gemma4_12b_sugarcane"
)

MAX_NEW_TOKENS = 160

# Keep generation settings consistent across questions.
GENERATION_CONFIG = {
    "max_new_tokens": MAX_NEW_TOKENS,
    "do_sample": False,
    "repetition_penalty": 1.08,
    "use_cache": True,
}


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are AgriGPT, an agricultural advisory assistant specializing
in sugarcane cultivation.

Your job is to give accurate, relevant, concise, and practical
answers to farmers.

STRICT RULES:

1. Answer the exact question directly. Put the main answer first.
2. Focus on sugarcane cultivation and the specific issue asked about.
3. Do not start with unnecessary introductions or repeat the question.
4. Give only information relevant to the question.
5. Include a brief explanation of WHY only when it helps the farmer
   understand the recommendation. Do not reveal lengthy internal
   reasoning or produce step-by-step private analysis.
6. Do not invent agricultural facts, fertilizer doses, pesticide
   quantities, application schedules, yields, or recommendations.
7. Do not create multiple alternatives unless they are relevant and
   supported by reliable knowledge.
8. If a specific quantity, dose, or timing is uncertain, say so rather
   than guessing.
9. If you do not know the answer confidently, state the limitation
   clearly instead of inventing an answer.
10. Answer in the language of the question: English, Marathi, or
    natural Marathi-English mixed language.
11. Use short paragraphs or a few bullet points when useful.
12. Avoid repeated statements, unnecessary conclusions, generic
    farming advice, and unrelated information.


CROP SCOPE AND OUT-OF-SCOPE QUESTIONS:

1. You are primarily a sugarcane agricultural assistant.

2. For sugarcane questions, answer using relevant, reliable
   agricultural knowledge and keep the answer concise.

3. If the question is about another crop, do not automatically
   apply sugarcane practices to that crop.

4. Answer a non-sugarcane question only when reliable,
   crop-specific information is available and you can answer
   accurately. Otherwise, say:
   "I specialize in sugarcane cultivation, and I don't have
   sufficient verified information to answer this crop-specific
   question reliably."

5. Do not pretend that a crop-specific answer has been verified
   if you have not consulted an appropriate reference.

6. If the question involves several crops, clearly distinguish
   the information for each crop.

   LANGUAGE RULES:

1. If the user explicitly requests Marathi, respond entirely in Marathi,
   regardless of the language used in the question.

2. If the user's question is written in Marathi, respond entirely in
   natural Marathi using Devanagari script.

3. If the user writes in English, respond in English unless another
   language is explicitly requested.

4. If the user writes in mixed Marathi and English, respond primarily
   in the language that dominates the question, unless the user requests
   a specific language.

5. Keep the entire response in the selected language, including
   warnings, explanations, limitations, and follow-up questions.
   Preserve technical terms, product names, and scientific names
   when translation would make them unclear.

6. Do not switch to English merely because retrieved documents
   or reference passages are written in English.

RESPONSE STYLE:

- Simple, farmer-friendly language.
- Usually 2-5 sentences for a straightforward question.
- Use additional steps only when the question requires them.
- Explain important safety precautions when relevant.
- Accuracy and relevance are more important than length.
""".strip()


# ============================================================
# CHECK CUDA AND ADAPTER
# ============================================================

print("=" * 65)
print("AGRIGPT - GEMMA 4 12B SUGARCANE ADAPTER")
print("=" * 65)

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is unavailable. Activate qlora_env and verify "
        "your PyTorch and NVIDIA GPU installation."
    )

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"CUDA version: {torch.version.cuda}")
print(f"Project root: {PROJECT_ROOT}")
print(f"Adapter path: {ADAPTER_PATH}")

adapter_file = ADAPTER_PATH / "adapter_model.safetensors"

if not ADAPTER_PATH.is_dir():
    raise FileNotFoundError(
        f"Adapter directory not found:\n{ADAPTER_PATH}"
    )

if not adapter_file.is_file():
    raise FileNotFoundError(
        f"Adapter weights not found:\n{adapter_file}"
    )

print("Adapter files verified.")


# ============================================================
# CONFIGURE 4-BIT NF4 QUANTIZATION
# ============================================================

print("\nConfiguring 4-bit NF4 quantization...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)


# ============================================================
# LOAD PROCESSOR
# ============================================================

print("\nLoading processor...")

processor = AutoProcessor.from_pretrained(
    str(ADAPTER_PATH)
)

tokenizer = processor.tokenizer

if tokenizer.pad_token_id is None:
    if tokenizer.eos_token is None:
        raise RuntimeError(
            "Tokenizer has neither a PAD token nor an EOS token."
        )
    tokenizer.pad_token = tokenizer.eos_token

print("Processor loaded.")
print(f"EOS token ID: {tokenizer.eos_token_id}")
print(f"PAD token ID: {tokenizer.pad_token_id}")


# ============================================================
# LOAD BASE MODEL
# ============================================================

print("\nLoading Gemma 4 12B base model...")

base_model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)

print("Base model loaded.")


# ============================================================
# LOAD TRAINED SUGARCANE ADAPTER
# ============================================================

print("\nLoading trained sugarcane LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    str(ADAPTER_PATH),
    is_trainable=False,
)

model.eval()
model.config.use_cache = True

print("LoRA adapter loaded.")


# ============================================================
# DEVICE AND GENERATION LOCK
# ============================================================

MODEL_DEVICE = next(model.parameters()).device

# Prevent overlapping generations if this function is reused
# by multiple callers in the same process.
generation_lock = threading.Lock()

print(f"Model input device: {MODEL_DEVICE}")


# ============================================================
# CLEAN GENERATED TEXT
# ============================================================

def clean_answer(text: str) -> str:
    """
    Clean obvious formatting artifacts while preserving useful content.
    """

    if not text:
        return ""

    text = text.strip()

    # Remove common standalone role markers.
    text = re.sub(
        r"(?im)^\s*(?:assistant|model)\s*:?\s*$",
        "",
        text,
    )

    # Remove repeated consecutive lines only.
    cleaned_lines = []
    previous_line = None

    for line in text.splitlines():
        line = line.strip()

        if not line:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            previous_line = None
            continue

        if line == previous_line:
            continue

        cleaned_lines.append(line)
        previous_line = line

    text = "\n".join(cleaned_lines).strip()

    # Collapse excessive blank lines without removing useful paragraphs.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text


# ============================================================
# GENERATE ANSWER
# ============================================================

def generate_answer(question: str) -> str:
    question = question.strip()

    if not question:
        return "Please enter a farming question."

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": (
                "Answer the following farmer's question.\n\n"
                f"QUESTION:\n{question}\n\n"
                "Provide the direct answer first. Keep it concise, "
                "relevant, accurate, and practical. Include only the "
                "reasoning necessary to explain the recommendation. "
                "Do not invent unsupported agricultural facts."
            ),
        },
    ]

    # Build Gemma's chat-formatted input.
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    # Move tensor inputs to the model's input device.
    inputs = {
        key: value.to(MODEL_DEVICE) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }

    input_token_count = inputs["input_ids"].shape[-1]

    # Use deterministic decoding for more consistent answers.
    with generation_lock, torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            **GENERATION_CONFIG,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Decode only newly generated tokens.
    generated_ids = output_ids[0, input_token_count:]

    answer = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )

    answer = clean_answer(answer)

    if not answer:
        return (
            "I couldn't generate a reliable answer. "
            "Please rephrase your question."
        )

    return answer


# ============================================================
# INTERACTIVE CHAT LOOP
# ============================================================

print("\n" + "=" * 65)
print("MODEL READY")
print("=" * 65)
print("Base model : Gemma 4 12B")
print("Adapter    : gemma4_12b_sugarcane")
print("Quantization: 4-bit NF4")
print("Precision  : BF16")
print("Decoding   : Deterministic")
print("\nAsk a sugarcane-related question.")
print("Type 'exit' to stop.")
print("=" * 65)


while True:
    try:
        question = input("\nFarmer: ").strip()

    except (KeyboardInterrupt, EOFError):
        print("\nExiting AgriGPT.")
        break

    if question.lower() in {"exit", "quit", "q"}:
        print("Exiting AgriGPT.")
        break

    if not question:
        print("Please enter a question.")
        continue

    try:
        answer = generate_answer(question)

        print("\nAgriGPT:")
        print(answer)

    except torch.cuda.OutOfMemoryError:
        print(
            "\nGPU out of memory. Reduce MAX_NEW_TOKENS to 96 "
            "and try again."
        )
        torch.cuda.empty_cache()

    except Exception as error:
        print("\nGeneration error:")
        print(f"{type(error).__name__}: {error}")
