import csv
from pathlib import Path

from first_search import passages, search as bm25_search
from semantic_search import semantic_search


questions_file = Path(__file__).parent / "evals" / "questions.csv"

with questions_file.open(encoding="utf-8", newline="") as file:
    questions = list(csv.DictReader(file))

if not questions:
    raise SystemExit("The evaluation CSV has no questions.")

bm25_correct = 0
semantic_correct = 0

for number, row in enumerate(questions, start=1):
    question = row["question"]
    expected = row["expected_source"]

    if expected not in passages:
        raise ValueError(f"Unknown section in answer key: {expected}")

    bm25_result = bm25_search(question)
    semantic_result = semantic_search(question)

    bm25_pass = bm25_result == expected
    semantic_pass = semantic_result == expected

    if bm25_pass:
        bm25_correct += 1
    if semantic_pass:
        semantic_correct += 1

    print(f"\n{number}. {question}")
    print(f"   Expected: {expected}")
    print(f"   BM25     [{'PASS' if bm25_pass else 'MISS'}] {bm25_result or 'No match'}")
    print(f"   Semantic [{'PASS' if semantic_pass else 'MISS'}] {semantic_result}")

total = len(questions)

print("\nTop-1 section accuracy")
print(f"BM25:     {bm25_correct}/{total} ({bm25_correct / total:.0%})")
print(f"Semantic: {semantic_correct}/{total} ({semantic_correct / total:.0%})")