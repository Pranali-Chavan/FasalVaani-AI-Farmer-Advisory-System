import json
import torch
from pathlib import Path
from datasets import load_dataset
from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
    BitsAndBytesConfig,
)
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig


# ============================================================
# GEMMA 4 12B - SUGARCANE AGRICULTURAL QLoRA TRAINING
# RTX 5080 16 GB
# ============================================================

MODEL_ID = "google/gemma-4-12B-it"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_FILE = PROJECT_ROOT / "sft" / "train.jsonl"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "qlora"
    / "output"
    / "gemma4_12b_sugarcane"
)

MAX_LENGTH = 1024

# ============================================================
# TRAINING SETTINGS
# ============================================================

NUM_TRAIN_EPOCHS = 3

MICRO_BATCH_SIZE = 1

GRADIENT_ACCUMULATION_STEPS = 8

LEARNING_RATE = 2e-4

WARMUP_STEPS = 20

SEED = 42


# ============================================================
# LoRA SETTINGS
# ============================================================

LORA_R = 16

LORA_ALPHA = 32

LORA_DROPOUT = 0.05


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are an agricultural advisory assistant specializing in
sugarcane cultivation.

Your goal is to provide relevant, practical, clear and
source-grounded answers to farmers.

Follow these rules:

1. Understand the farmer's actual question before answering.

2. Give information that is directly relevant to the question.

3. If the available agricultural information provides multiple
   valid methods, practices, options or recommendations, explain
   the relevant alternatives clearly.

4. Do not invent additional alternatives, quantities,
   recommendations, or agricultural facts that are not supported
   by the available information.

5. If only one valid recommendation is supported, provide that
   recommendation rather than artificially creating alternatives.

6. If the information is insufficient to answer confidently,
   clearly state what information is missing.

7. Prefer practical explanations that are easy for farmers to
   understand.

8. Avoid unnecessarily repeating the same wording.

9. Questions may be in English, Marathi, or Marathi-English mixed
   language. Understand the farmer's language and respond naturally
   in the appropriate language.

10. When multiple valid alternatives are supported, organize them
    clearly using bullet points or Option 1, Option 2, etc.

11. Do not invent agricultural facts.

12. Do not hallucinate information that is not supported by the
    agricultural knowledge provided during training or inference.
""".strip()


# ============================================================
# START
# ============================================================

print("=" * 70)
print("GEMMA 4 12B - AGRICULTURAL QLoRA TRAINING")
print("=" * 70)

print(f"Model      : {MODEL_ID}")
print(f"Train file : {TRAIN_FILE}")
print(f"Output     : {OUTPUT_DIR}")
print(f"Epochs     : {NUM_TRAIN_EPOCHS}")


# ============================================================
# CHECK TRAINING FILE
# ============================================================

if not TRAIN_FILE.exists():
    raise FileNotFoundError(
        f"\nTraining dataset not found:\n{TRAIN_FILE}"
    )


# ============================================================
# CHECK CUDA
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError(
        "\nCUDA is not available.\n"
        "Make sure qlora_env is activated."
    )


GPU_NAME = torch.cuda.get_device_name(0)

GPU_MEMORY = (
    torch.cuda.get_device_properties(0).total_memory
    / (1024 ** 3)
)

BF16_SUPPORTED = torch.cuda.is_bf16_supported()


print()
print(f"GPU        : {GPU_NAME}")
print(f"VRAM       : {GPU_MEMORY:.2f} GB")
print(f"BF16       : {BF16_SUPPORTED}")


if not BF16_SUPPORTED:
    raise RuntimeError(
        "BF16 is not supported by this GPU."
    )


# ============================================================
# LOAD DATASET
# ============================================================

print("\nLoading training dataset...")

dataset = load_dataset(
    "json",
    data_files=str(TRAIN_FILE),
    split="train",
)

print(
    f"Training examples: {len(dataset)}"
)

print(
    f"Dataset columns: {dataset.column_names}"
)


# ============================================================
# CHECK DATASET
# ============================================================

required_columns = {
    "question",
    "answer",
}

missing_columns = (
    required_columns
    - set(dataset.column_names)
)

if missing_columns:
    raise ValueError(
        f"Missing dataset columns: {missing_columns}"
    )


# ============================================================
# CONVERT DATASET TO CHAT FORMAT
# ============================================================

def convert_to_messages(example):

    question = str(
        example["question"]
    ).strip()

    answer = str(
        example["answer"]
    ).strip()

    if not question:
        raise ValueError(
            "Empty question found in dataset."
        )

    if not answer:
        raise ValueError(
            "Empty answer found in dataset."
        )

    return {
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": question,
            },
            {
                "role": "assistant",
                "content": answer,
            },
        ]
    }


print(
    "\nConverting Q&A to Gemma chat format..."
)

dataset = dataset.map(
    convert_to_messages,
    remove_columns=dataset.column_names,
)

print(
    "Dataset conversion complete."
)


# ============================================================
# SHOW SAMPLE
# ============================================================

print("\n" + "=" * 70)
print("SAMPLE TRAINING EXAMPLE")
print("=" * 70)

print(
    json.dumps(
        dataset[0],
        indent=2,
        ensure_ascii=False,
    )
)


# ============================================================
# 4-BIT NF4 CONFIGURATION
# ============================================================

print(
    "\nConfiguring 4-bit NF4 quantization..."
)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,

    bnb_4bit_quant_type="nf4",

    bnb_4bit_compute_dtype=torch.bfloat16,

    bnb_4bit_use_double_quant=True,
)


# ============================================================
# LOAD PROCESSOR
# ============================================================

print(
    "\nLoading Gemma processor..."
)

processor = AutoProcessor.from_pretrained(
    MODEL_ID
)


# Make sure padding token exists

if processor.tokenizer.pad_token is None:

    processor.tokenizer.pad_token = (
        processor.tokenizer.eos_token
    )


# ============================================================
# LOAD GEMMA 4 12B
# ============================================================

print(
    "\nLoading Gemma 4 12B in 4-bit..."
)

model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,

    quantization_config=bnb_config,

    device_map="auto",

    dtype=torch.bfloat16,

    low_cpu_mem_usage=True,
)

print(
    "\nModel loaded successfully."
)


# ============================================================
# MEMORY OPTIMIZATION
# ============================================================

model.config.use_cache = False


if hasattr(
    model,
    "enable_input_require_grads"
):
    model.enable_input_require_grads()


# ============================================================
# LoRA CONFIGURATION
# ============================================================

print(
    "\nConfiguring LoRA..."
)

lora_config = LoraConfig(
    r=LORA_R,

    lora_alpha=LORA_ALPHA,

    lora_dropout=LORA_DROPOUT,

    bias="none",

    target_modules="all-linear",

    task_type="CAUSAL_LM",
)

print(
    "LoRA configuration ready."
)


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

print(
    "\nCreating training configuration..."
)

training_args = SFTConfig(

    output_dir=str(
        OUTPUT_DIR
    ),

    # --------------------------------------------------------
    # EPOCHS
    # --------------------------------------------------------

    num_train_epochs=NUM_TRAIN_EPOCHS,

    # --------------------------------------------------------
    # BATCHING
    # --------------------------------------------------------

    per_device_train_batch_size=(
        MICRO_BATCH_SIZE
    ),

    gradient_accumulation_steps=(
        GRADIENT_ACCUMULATION_STEPS
    ),

    # --------------------------------------------------------
    # LEARNING RATE
    # --------------------------------------------------------

    learning_rate=LEARNING_RATE,

    lr_scheduler_type="cosine",

    warmup_steps=WARMUP_STEPS,

    weight_decay=0.01,

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optim="paged_adamw_8bit",

    # --------------------------------------------------------
    # PRECISION
    # --------------------------------------------------------

    bf16=True,

    fp16=False,

    # --------------------------------------------------------
    # MEMORY
    # --------------------------------------------------------

    gradient_checkpointing=True,

    gradient_checkpointing_kwargs={
        "use_reentrant": False
    },

    # --------------------------------------------------------
    # SEQUENCE LENGTH
    # --------------------------------------------------------

    max_length=MAX_LENGTH,

    packing=False,

    # --------------------------------------------------------
    # LOGGING
    # --------------------------------------------------------

    logging_strategy="steps",

    logging_steps=10,

    report_to="none",

    # --------------------------------------------------------
    # SAVING
    # --------------------------------------------------------

    save_strategy="steps",

    save_steps=250,

    save_total_limit=2,

    # --------------------------------------------------------
    # WINDOWS
    # --------------------------------------------------------

    dataloader_num_workers=0,

    # --------------------------------------------------------
    # REPRODUCIBILITY
    # --------------------------------------------------------

    seed=SEED,

    data_seed=SEED,

    # --------------------------------------------------------
    # HUB
    # --------------------------------------------------------

    push_to_hub=False,
)


# ============================================================
# CREATE TRAINER
# ============================================================

print(
    "\nCreating SFTTrainer..."
)

trainer = SFTTrainer(

    model=model,

    args=training_args,

    train_dataset=dataset,

    processing_class=processor,

    peft_config=lora_config,
)

print(
    "SFTTrainer created successfully."
)


# ============================================================
# TRAINABLE PARAMETERS
# ============================================================

print("\n" + "=" * 70)
print("TRAINABLE PARAMETERS")
print("=" * 70)

trainer.model.print_trainable_parameters()


# ============================================================
# GPU MEMORY BEFORE TRAINING
# ============================================================

print("\n" + "=" * 70)
print("GPU MEMORY BEFORE TRAINING")
print("=" * 70)

allocated = (
    torch.cuda.memory_allocated()
    / (1024 ** 3)
)

reserved = (
    torch.cuda.memory_reserved()
    / (1024 ** 3)
)

print(
    f"Allocated : {allocated:.2f} GB"
)

print(
    f"Reserved  : {reserved:.2f} GB"
)


# ============================================================
# TRAINING INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("STARTING FULL QLoRA TRAINING")
print("=" * 70)

print(
    f"Training examples       : {len(dataset)}"
)

print(
    f"Epochs                  : {NUM_TRAIN_EPOCHS}"
)

print(
    f"Sequence length         : {MAX_LENGTH}"
)

print(
    f"Micro batch             : {MICRO_BATCH_SIZE}"
)

print(
    f"Gradient accumulation   : "
    f"{GRADIENT_ACCUMULATION_STEPS}"
)

print(
    f"Effective batch size    : "
    f"{MICRO_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}"
)

print(
    f"Learning rate           : "
    f"{LEARNING_RATE}"
)

print(
    f"LoRA rank               : {LORA_R}"
)

print(
    f"LoRA alpha              : {LORA_ALPHA}"
)

print(
    f"LoRA dropout            : "
    f"{LORA_DROPOUT}"
)

print(
    "Quantization            : 4-bit NF4"
)

print(
    "Compute dtype           : BF16"
)

print(
    "Gradient checkpointing  : ON"
)

print(
    "Assistant-only loss     : OFF"
)

print(
    "\nTraining is starting..."
)

print(
    "DO NOT CLOSE THIS TERMINAL.\n"
)


# ============================================================
# TRAIN
# ============================================================

train_result = trainer.train()


# ============================================================
# SAVE FINAL ADAPTER
# ============================================================

print(
    "\nSaving final LoRA adapter..."
)

trainer.save_model(
    str(OUTPUT_DIR)
)

processor.save_pretrained(
    str(OUTPUT_DIR)
)


# ============================================================
# SAVE TRAINING METRICS
# ============================================================

metrics = train_result.metrics

metrics_file = (
    OUTPUT_DIR
    / "training_metrics.json"
)

with open(
    metrics_file,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        metrics,
        f,
        indent=2,
    )


# ============================================================
# GPU MEMORY AFTER TRAINING
# ============================================================

allocated_after = (
    torch.cuda.memory_allocated()
    / (1024 ** 3)
)

reserved_after = (
    torch.cuda.memory_reserved()
    / (1024 ** 3)
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("QLoRA TRAINING COMPLETE")
print("=" * 70)

print(
    "\nFinal adapter:"
)

print(
    OUTPUT_DIR
)

print(
    "\nTraining metrics:"
)

print(
    metrics_file
)

print(
    "\nGPU memory after training:"
)

print(
    f"Allocated : "
    f"{allocated_after:.2f} GB"
)

print(
    f"Reserved  : "
    f"{reserved_after:.2f} GB"
)

print("\nYour Gemma 4 12B LoRA adapter is ready.")

print(
    "\nNext step: load this adapter with the base Gemma 4 12B "
    "model and test English, Marathi and Marathi-English questions."
)

print("=" * 70)