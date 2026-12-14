import json
from collections import Counter

with open(
    "classified/sft_candidates.json",
    "r",
    encoding="utf-8"
) as f:
    data = json.load(f)

topic_counts = Counter(
    item.get("topic", "missing")
    for item in data
)

print("Total SFT candidates:", len(data))
print("\nTopics:")
print("-" * 40)

for topic, count in topic_counts.most_common():
    print(f"{topic:25} {count}")

print("\nSum of topic counts:", sum(topic_counts.values()))