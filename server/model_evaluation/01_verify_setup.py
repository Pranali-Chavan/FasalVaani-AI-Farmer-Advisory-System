
import json
import sys
from pathlib import Path

print("=" * 65)
print("AgriGPT - Gemma 4 + LoRA Evaluation Setup Verification")
print("=" * 65)

ROOT = Path(r"D:\ai farmer dataset")
ADAPTER = ROOT / "qlora" / "output" / "gemma4_12b_sugarcane"
TEST_FILE = ROOT / "sft" / "test.jsonl"
BASE_MODEL = "google/gemma-4-12B-it"

checks = []

def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    checks.append(condition)
    print(f"[{status}] {name}")
    if detail:
        print(f"       {detail}")

# 1. Files
print("\n1. FILE VERIFICATION")

check("Project directory", ROOT.is_dir(), str(ROOT))
check("Test dataset", TEST_FILE.is_file(), str(TEST_FILE))
check("Adapter configuration",
      (ADAPTER / "adapter_config.json").is_file())
check("Adapter weights",
      (ADAPTER / "adapter_model.safetensors").is_file())
check("Processor configuration",
      (ADAPTER / "processor_config.json").is_file())

# 2. Adapter configuration
print("\n2. ADAPTER CONFIGURATION")

if (ADAPTER / "adapter_config.json").exists():
    config = json.loads(
        (ADAPTER / "adapter_config.json").read_text(encoding="utf-8")
    )

    check(
        "Correct base model",
        config.get("base_model_name_or_path") == BASE_MODEL,
        config.get("base_model_name_or_path")
    )

    print("       PEFT type:", config.get("peft_type"))
    print("       LoRA rank:", config.get("r"))
    print("       LoRA alpha:", config.get("lora_alpha"))
    print("       LoRA dropout:", config.get("lora_dropout"))
    print("       Target modules:", len(config.get("target_modules", [])))

# 3. Dataset inspection
print("\n3. TEST DATASET")

rows = []
invalid_lines = []

if TEST_FILE.exists():
    with TEST_FILE.open("r", encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if not item.get("question") or not item.get("answer"):
                    invalid_lines.append(line_number)
                else:
                    rows.append(item)
            except json.JSONDecodeError:
                invalid_lines.append(line_number)

    check("Dataset has 529 examples", len(rows) == 529,
          f"Valid examples: {len(rows)}")

    check("All rows have question and answer",
          len(invalid_lines) == 0,
          f"Invalid lines: {invalid_lines[:10]}")

    devanagari = sum(
        1 for x in rows
        if any("\u0900" <= c <= "\u097F"
               for c in x["question"] + x["answer"])
    )

    english_like = sum(
        1 for x in rows
        if any("a" <= c.lower() <= "z"
               for c in x["question"])
    )

    print("       Examples containing Devanagari:", devanagari)
    print("       Questions containing Latin letters:", english_like)

    topics = {}
    for item in rows:
        topic = item.get("metadata", {}).get("topic", "unknown")
        topics[topic] = topics.get(topic, 0) + 1

    print("       Topic distribution:")
    for topic, count in sorted(topics.items()):
        print(f"          {topic}: {count}")

    print("\n       First question:", rows[0]["question"])
    print("       First answer:", rows[0]["answer"])

    if any("\ufffd" in x["question"] + x["answer"] for x in rows):
        print("       WARNING: Unicode replacement characters detected.")

# 4. Environment
print("\n4. PYTHON ENVIRONMENT")

try:
    import torch
    import transformers
    import peft
    import bitsandbytes

    print("       Python:", sys.version.split()[0])
    print("       PyTorch:", torch.__version__)
    print("       Transformers:", transformers.__version__)
    print("       PEFT:", peft.__version__)
    print("       Bitsandbytes:", bitsandbytes.__version__)

    check("CUDA available", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("       GPU:", torch.cuda.get_device_name(0))
        print("       VRAM:",
              round(torch.cuda.get_device_properties(0).total_memory
                    / (1024 ** 3), 2), "GB")

    check(
        "Gemma 4 model class available",
        hasattr(transformers, "AutoModelForMultimodalLM")
    )

    check(
        "AutoProcessor available",
        hasattr(transformers, "AutoProcessor")
    )

except Exception as exc:
    check("Environment imports", False, str(exc))

# 5. Final
print("\n" + "=" * 65)
print("SETUP VERIFICATION SUMMARY")
print("=" * 65)

passed = sum(checks)
failed = len(checks) - passed

print("Passed:", passed)
print("Failed:", failed)

if failed == 0:
    print("\nAll setup checks passed.")
    print("Ready for the model-loading smoke test.")
else:
    print("\nSome checks failed. Resolve them before loading the model.")
