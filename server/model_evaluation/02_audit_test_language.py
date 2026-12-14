
import json
from pathlib import Path
from collections import Counter

TEST_FILE = Path(r"D:\ai farmer dataset\sft\test.jsonl")

def has_devanagari(text):
    return any("\u0900" <= char <= "\u097F" for char in text)

records = []

with TEST_FILE.open("r", encoding="utf-8-sig") as file:
    for line in file:
        if line.strip():
            records.append(json.loads(line))

question_counts = Counter()
answer_counts = Counter()
topic_counts = Counter()

for item in records:
    question = item["question"]
    answer = item["answer"]
    topic = item.get("metadata", {}).get("topic", "unknown")

    q_language = "Marathi/Devanagari" if has_devanagari(question) else "No Devanagari"
    a_language = "Marathi/Devanagari" if has_devanagari(answer) else "No Devanagari"

    question_counts[q_language] += 1
    answer_counts[a_language] += 1

    topic_counts[topic] += 1

print("=" * 65)
print("AgriGPT Test Dataset Language Audit")
print("=" * 65)

print("\nQUESTION LANGUAGE")
for language, count in question_counts.items():
    print(f"{language}: {count} ({count / len(records) * 100:.2f}%)")

print("\nREFERENCE ANSWER LANGUAGE")
for language, count in answer_counts.items():
    print(f"{language}: {count} ({count / len(records) * 100:.2f}%)")

marathi_questions = [
    item for item in records
    if has_devanagari(item["question"])
]

english_questions = [
    item for item in records
    if not has_devanagari(item["question"])
]

print("\nMARATHI QUESTION EXAMPLES")
for item in marathi_questions[:10]:
    print("\nQuestion:", item["question"])
    print("Answer:", item["answer"])

print("\nENGLISH QUESTION EXAMPLES")
for item in english_questions[:3]:
    print("\nQuestion:", item["question"])
    print("Answer:", item["answer"])

print("\nTOPIC DISTRIBUTION")
for topic, count in sorted(topic_counts.items()):
    print(f"{topic}: {count}")

print("\nTOTAL RECORDS:", len(records))
print("MARATHI QUESTIONS:", len(marathi_questions))
print("ENGLISH/OTHER QUESTIONS:", len(english_questions))
