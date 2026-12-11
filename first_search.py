import re

from rank_bm25 import BM25Okapi

from pathlib import Path


def load_passages(folder):
    passages = {}

    for path in sorted(folder.glob("*.md")):
        document = path.read_text(encoding="utf-8")

        for section in re.split(r"^## ", document, flags=re.MULTILINE)[1:]:
            heading, _, body = section.partition("\n")
            body = body.strip()

            if body:
                source = f"{path.name} §{heading.strip()}"
                passages[source] = body

    return passages


sop_folder = Path(__file__).resolve().parent / "sops"
passages = load_passages(sop_folder)

if not passages:
    raise SystemExit(f"No SOP sections found. Check for .md files with ## headings in {sop_folder}")

print(f"Loaded {len(passages)} SOP sections.")



def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


passage_ids = list(passages)
index = BM25Okapi([tokenize(passages[key]) for key in passage_ids])


def bm25_ranking(question):
    scores = index.get_scores(tokenize(question))
    ranked = sorted(zip(passage_ids, scores), key=lambda item: item[1], reverse=True)
    return [source for source, score in ranked if score > 0]


def search(question):
    ranked = bm25_ranking(question)
    return ranked[0] if ranked else None

if __name__ == "__main__":
    question = input("Ask about a procedure: ")
    source = search(question)

    if source is None:
        print("No passage scored above zero.")
    else:
        print(f"\n[{source}] {passages[source]}")