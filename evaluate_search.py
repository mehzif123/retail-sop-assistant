import csv
from pathlib import Path

from first_search import passages, search


questions_file = Path(__file__).parent / "evals" / "questions.csv"
correct = 0
total = 0

with questions_file.open(encoding="utf-8", newline="") as file:
    for row in csv.DictReader(file):
        question = row["question"]
        expected = row["expected_source"]

        if expected not in passages:
            raise ValueError(f"Answer key refers to an unknown section: {expected}")

        actual = search(question)
        total += 1

        if actual == expected:
            correct += 1
            print(f"PASS  {question}")
        else:
            print(f"MISS  {question}")
            print(f"      Expected: {expected}")
            print(f"      Returned: {actual or 'No match'}")

print(f"\nBM25 top-1 accuracy: {correct}/{total} ({correct / total:.0%})")