import json
from pathlib import Path
from courier_evidence import asks_for_courier_name, quote_identifies_courier
from ollama import chat
from pydantic import BaseModel

from first_search import bm25_ranking, passages
from hybrid_search import fuse_rankings
from reranker import rerank
from semantic_search import semantic_ranking


class EvidenceAnswer(BaseModel):
    source_id: str
    quote: str


prompt_file = Path(__file__).parent / "prompts" / "answer_v2.txt"
system_prompt = prompt_file.read_text(encoding="utf-8")

class AnswerCheck(BaseModel):
    answer_span: str


def quote_answers_question(question, quote):
    instructions = (
        "Read the question and the quoted evidence. "
        "Extract the shortest exact phrase from the quote that directly "
        "answers the question. Preserve any condition needed for correctness. "
        "If the requested detail is absent, return an empty answer_span. "
        "For example, if someone asks how long a task takes and the quote "
        "only says who performs it, the answer_span must be empty."
    )

    response = chat(
        model="qwen2.5:1.5b",
        messages=[
            {"role": "system", "content": instructions},
            {
                "role": "user",
                "content": json.dumps({"question": question, "quote": quote}),
            },
        ],
        format=AnswerCheck.model_json_schema(),
        options={"temperature": 0},
    )

    check = AnswerCheck.model_validate_json(response.message.content)
    span = " ".join(check.answer_span.split())
    return bool(span) and span in quote

def ask(question):
    hybrid = fuse_rankings(bm25_ranking(question), semantic_ranking(question))
    ranked = rerank(question, hybrid[:2])

    # Give the model short IDs. Python keeps the actual filenames and headings.
    sources = {
        f"S{position}": source
        for position, (source, score) in enumerate(ranked, start=1)
    }
    evidence = {
        source_id: {"section": source, "text": passages[source]}
        for source_id, source in sources.items()
    }

    response = chat(
        model="qwen2.5:1.5b",
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps({"question": question, "sections": evidence}),
            },
        ],
        format=EvidenceAnswer.model_json_schema(),
        options={"temperature": 0},
    )
    answer = EvidenceAnswer.model_validate_json(response.message.content)

    if not answer.source_id and not answer.quote.strip():
        return "The retrieved SOP sections do not specify an answer."

    source = sources.get(answer.source_id)
    if source is None:
        return "Could not verify the citation: the model returned an unknown source."

    # Markdown line breaks can differ even when the words are identical.
    quote = " ".join(answer.quote.split())
    original = " ".join(passages[source].split())

    if not quote or quote not in original:
        return "Could not verify the citation: the quote did not match the source."

    if asks_for_courier_name(question):
        if not quote_identifies_courier(quote, passages[source]):
            return "I could not verify a courier company name in the cited SOP section."
    elif not quote_answers_question(question, quote):
        return "I could not find a direct answer in the retrieved SOP evidence."

    return f'"{quote}"\nSource: {source}'


if __name__ == "__main__":
    while True:
        question = input("\nAsk about a procedure (Enter to exit): ").strip()
        if not question:
            break
        print(ask(question))