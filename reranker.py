from sentence_transformers import CrossEncoder

from first_search import bm25_ranking, passages
from hybrid_search import fuse_rankings
from semantic_search import semantic_ranking


model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", device="cpu")


def rerank(question, candidates):
    if not candidates:
        return []

    pairs = [(question, passages[source]) for source in candidates]
    scores = model.predict(pairs, show_progress_bar=False)

    return sorted(
        zip(candidates, scores),
        key=lambda item: item[1],
        reverse=True,
    )


if __name__ == "__main__":
    question = input("Ask about a procedure: ")
    candidates = fuse_rankings(bm25_ranking(question), semantic_ranking(question))[:2]

    print("\nHybrid order:")
    for position, source in enumerate(candidates, start=1):
        print(f"{position}. {source}")

    print("\nReranked order:")
    for position, (source, score) in enumerate(rerank(question, candidates), start=1):
        print(f"{position}. {source} (score {score:.3f})")
        print(f"   {passages[source]}")