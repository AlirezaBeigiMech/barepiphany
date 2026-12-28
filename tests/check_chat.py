"""Score a completed tests/chat.txt run without calling the model again."""
import csv
import json
import sys
from pathlib import Path

if len(sys.argv) != 2:
    sys.exit("Usage: python3 tests/check_chat.py results/host")

run = Path(sys.argv[1])
with run.with_suffix(".csv").open() as stream:
    rows = list(csv.DictReader(stream))
answers = run.with_suffix(".txt").read_text(encoding="utf-8").splitlines()
cases = [
    ("instruction", 0, "ok"),
    ("memory", 0, "lemon"),
    ("sign", 1, "gate 42"),
    ("left_to_right", 2, "right"),
    ("right_to_left", 2, "left"),
]
if len(answers) != len(cases) or len(rows) != len(cases):
    sys.exit("Expected five single-line answers and five timing records.")

scores = {}
for index, (name, images, expected) in enumerate(cases):
    row = rows[index]
    if int(row["turn"]) != index + 1 or int(row["images"]) != images:
        sys.exit(f"Unexpected turn or image count for {name}")
    if not 0 < float(row["first_token_ms"]) <= float(row["total_ms"]):
        sys.exit(f"Invalid timing for {name}")
    actual = answers[index].strip().lower().rstrip(".!")
    scores[name] = actual == expected and row["limited"] == "0"

print(json.dumps(scores, indent=2))
sys.exit(0 if all(scores.values()) else 1)
