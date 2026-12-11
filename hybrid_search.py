from first_search import bm25_ranking, passages
from semantic_search import semantic_ranking


def fuse_rankings(bm25_results, semantic_results):
    fusion_scores = {}

    for ranking in (bm25_results, semantic_results):
        for position, source in enumerate(ranking, start=1):
            contribution = 1 / (60 + position)
            fusion_scores[source] = fusion_scores.get(source, 0.0) + contribution

    # Equal fusion scores are resolved by source name for a repeatable result.
    return sorted(fusion_scores, key=lambda source: (-fusion_scores[source], source))


if __name__ == "__main__":
    question = input("Ask about a procedure: ")
    ranked = fuse_rankings(bm25_ranking(question), semantic_ranking(question))

    for position, source in enumerate(ranked[:3], start=1):
        print(f"\n{position}. [{source}]\n{passages[source]}")