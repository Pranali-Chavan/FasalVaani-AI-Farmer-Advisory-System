import json
from collections import Counter

with open(
    "classified/sft_candidates.json",
    "r",
    encoding="utf-8"
) as f:
    data = json.load(f)

topic_counts = Counter(
    item["topic"]
    for item in data
)

print("SFT candidates by topic:")
print("-" * 40)

for topic, count in topic_counts.most_common():
    print(f"{topic:25} {count}")