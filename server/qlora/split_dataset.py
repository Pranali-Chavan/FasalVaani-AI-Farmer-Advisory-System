import json
import random
from pathlib import Path

# ============================================================
# SFT DATASET TRAIN / TEST SPLIT
# ============================================================

# Project root = D:\ai farmer dataset
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "sft" / "clean_sft_v2.jsonl"
TRAIN_FILE = PROJECT_ROOT / "sft" / "train.jsonl"
TEST_FILE = PROJECT_ROOT / "sft" / "test.jsonl"

TRAIN_RATIO = 0.90
TEST_RATIO = 0.10
SEED = 42


print("=" * 60)
print("SFT DATASET TRAIN / TEST SPLIT")
print("=" * 60)

print(f"Project root : {PROJECT_ROOT}")
print(f"Input file   : {INPUT_FILE}")

# ------------------------------------------------------------
# Check input
# ------------------------------------------------------------

if not INPUT_FILE.exists():
    print("\nERROR: Dataset file was not found!")
    print(f"Expected location:\n{INPUT_FILE}")
    raise SystemExit(1)

# ------------------------------------------------------------
# Load JSONL
# ------------------------------------------------------------

records = []

with open(INPUT_FILE, "r", encoding="utf-8") as f:

    for line_number, line in enumerate(f, start=1):

        line = line.strip()

        if not line:
            continue

        try:
            record = json.loads(line)
            records.append(record)

        except json.JSONDecodeError as e:
            print(
                f"WARNING: Invalid JSON at line "
                f"{line_number}: {e}"
            )

print(f"\nLoaded records: {len(records)}")

if len(records) < 2:
    raise ValueError("Dataset must contain at least 2 records.")

# ------------------------------------------------------------
# Shuffle
# ------------------------------------------------------------

random.seed(SEED)
random.shuffle(records)

# ------------------------------------------------------------
# Split
# ------------------------------------------------------------

train_size = int(len(records) * TRAIN_RATIO)

train_records = records[:train_size]
test_records = records[train_size:]

# ------------------------------------------------------------
# Save TRAIN
# ------------------------------------------------------------

with open(TRAIN_FILE, "w", encoding="utf-8") as f:

    for record in train_records:

        f.write(
            json.dumps(
                record,
                ensure_ascii=False
            ) + "\n"
        )

# ------------------------------------------------------------
# Save TEST
# ------------------------------------------------------------

with open(TEST_FILE, "w", encoding="utf-8") as f:

    for record in test_records:

        f.write(
            json.dumps(
                record,
                ensure_ascii=False
            ) + "\n"
        )

# ------------------------------------------------------------
# Final statistics
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("SPLIT COMPLETE")
print("=" * 60)

print(f"Total records : {len(records)}")
print(f"Training      : {len(train_records)}")
print(f"Testing       : {len(test_records)}")

print(
    f"\nTraining : "
    f"{len(train_records) / len(records) * 100:.2f}%"
)

print(
    f"Testing  : "
    f"{len(test_records) / len(records) * 100:.2f}%"
)

print("\nCreated files:")

print(f"TRAIN:")
print(f"  {TRAIN_FILE}")

print(f"\nTEST:")
print(f"  {TEST_FILE}")

print("=" * 60)