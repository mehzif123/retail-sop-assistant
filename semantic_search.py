from sentence_transformers import SentenceTransformer

from first_search import passages


MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

model = SentenceTransformer(MODEL_NAME, device="cpu")

# Keep each source ID in the same position as its passage vector.
source_ids = list(passages)
section_texts = [passages[source] for source in source_ids]

section_vectors = model.encode(
    section_texts,
    normalize_embeddings=True,
    convert_to_numpy=True,
)


def semantic_ranking(question):
    query_vector = model.encode(
        QUERY_PREFIX + question,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    scores = section_vectors @ query_vector
    ranked = sorted(zip(source_ids, scores), key=lambda item: item[1], reverse=True)
    return [source for source, score in ranked]


def semantic_search(question):
    return semantic_ranking(question)[0]


if __name__ == "__main__":
    question = input("Ask about a procedure: ")
    source = semantic_search(question)
    print(f"\n[{source}] {passages[source]}")