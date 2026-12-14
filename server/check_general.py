import json

with open(
    "classified/sft_candidates.json",
    "r",
    encoding="utf-8"
) as f:
    data = json.load(f)

general = [
    item for item in data
    if item["topic"] == "general"
]

print("General SFT candidates:", len(general))

for item in general[:20]:

    print("\n" + "=" * 70)
    print("ID:", item["id"])
    print("Source:", item["source"])
    print("Page:", item["page"])
    print("Section:", item["section"])
    print("Text:", item["text"][:500])