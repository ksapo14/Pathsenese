from pathlib import Path
from collections import Counter

LABELS_DIR = "/home/eakbowman/datasets/d/train/labels"

counter = Counter()
for lbl_path in Path(LABELS_DIR).glob("*.txt"):
    with open(lbl_path) as f:
        for line in f:
            cls_id = int(line.strip().split()[0])
            counter[cls_id] += 1

# Map to your class names
names = {0: "crosswalk_go", 1: "crosswalk_stop"}  # ← match your data.yaml order
for cls_id, count in sorted(counter.items()):
    print(f"  Class {cls_id} ({names[cls_id]}): {count} instances")

total = sum(counter.values())
for cls_id, count in sorted(counter.items()):
    print(f"  {names[cls_id]}: {count/total*100:.1f}% of dataset")
