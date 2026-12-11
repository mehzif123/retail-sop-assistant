import csv
from reranker import rerank
from pathlib import Path

from first_search import bm25_ranking, passages
from semantic_search import semantic_ranking
from hybrid_search import fuse_rankings


questions_file = Path(__file__).parent / "evals" / "questions.csv"
totals = {"BM25": 0, "Semantic": 0, "Hybrid": 0, "Reranked": 0}

with questions_file.open(encoding="utf-8", newline="") as file:
    questions = list(csv.DictReader(file))

if not questions:
    raise SystemExit("The evaluation CSV has no questions.")

for number, row in enumerate(questions, start=1):
    question = row["question"]
    expected = row["expected_source"]

    if expected not in passages:
        raise ValueError(f"Unknown section in answer key: {expected}")

    bm25 = bm25_ranking(question)
    semantic = semantic_ranking(question)
    hybrid = fuse_rankings(bm25, semantic)
    scored_candidates = rerank(question, hybrid[:2])
    reranked = [source for source, score in scored_candidates]

    print(f"\n{number}. {question}")
    for name, ranking in (
        ("BM25", bm25),
        ("Semantic", semantic),
        ("Hybrid", hybrid),
        ("Reranked", reranked),
    ):
        winner = ranking[0] if ranking else None
        if winner == expected:
            totals[name] += 1
            print(f"   {name:<8} PASS  {winner}")
        else:
            rank = ranking.index(expected) + 1 if expected in ranking else "absent"
            print(f"   {name:<8} MISS  {winner or 'No match'}")
            print(f"                 Expected section rank: {rank}")

print("\nTop-1 section accuracy")
for name, correct in totals.items():
    print(f"{name:<8} {correct}/{len(questions)} ({correct / len(questions):.0%})")