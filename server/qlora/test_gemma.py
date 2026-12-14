import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM, BitsAndBytesConfig

MODEL_ID = "google/gemma-4-12B-it"

print("=" * 60)
print("Gemma 4 12B - QLoRA Load Test")
print("=" * 60)

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

print("\nLoading processor...")
processor = AutoProcessor.from_pretrained(
    MODEL_ID
)

print("Loading model in 4-bit...")

model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)

print("\n" + "=" * 60)
print("MODEL LOADED SUCCESSFULLY")
print("=" * 60)

print(f"Model class: {model.__class__.__name__}")

allocated = torch.cuda.memory_allocated() / 1024**3
reserved = torch.cuda.memory_reserved() / 1024**3

print(f"GPU memory allocated: {allocated:.2f} GB")
print(f"GPU memory reserved:  {reserved:.2f} GB")

print("\nQLoRA 4-bit loading test PASSED.")