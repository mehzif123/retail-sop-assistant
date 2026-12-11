# retail-sop-assistant
A RAG assistant that answers questions about fictional retail procedures and cites the supporting passages.

## Search evaluation

I tested the BM25 keyword search on 10 questions across 3 fictional retail SOPs containing 7 searchable sections. A question counted as correct when the expected section ranked first.

| Question type | Correct first result |
|---|---:|
| Exact case codes | 3/3 |
| Direct procedural questions | 4/4 |
| Questions phrased in everyday customer language | 2/3 |
| **Overall top-1 accuracy** | **9/10 (90%)** |

### Example miss

For “I opened the box and one of my purchases wasn't inside. Which case applies?”, the search found the correct *Incomplete Order* SOP but returned §2, “First action.” The expected result was §1, “When to use this procedure,” because the customer was asking which case applied.

### Next experiment

Run semantic search on the same 10 questions and compare which sections rank first. Check whether it resolves the example miss while preserving the three correct case-code matches.

To reproduce the baseline, run `python evaluate_search.py` from the repository root.

## Search evaluation

BM25 keyword search and semantic search (`BAAI/bge-small-en-v1.5`) each achieved **90% top-1 section accuracy** on the same 10 questions. Both searched seven sections across three fictional retail SOPs. A result counted as correct only when the first result matched the exact section in the answer key.

| Question type | BM25 | Semantic search |
|---|---:|---:|
| Exact case codes | 3/3 | 3/3 |
| Direct procedural questions | 4/4 | 4/4 |
| Questions in everyday customer language | 2/3 | 2/3 |
| **Overall** | **9/10** | **9/10** |

### Where the results differed

| Customer question | BM25 result | Semantic result |
|---|---|---|
| “My package is running late. How do I find out when it will get here?” | Correctly found **Delayed Delivery §2**, which explains how to get an updated arrival estimate. | Returned **Missing Delivery §1**, which covers parcels marked as delivered. |
| “I opened the box and one of my purchases wasn't inside. Which case applies?” | Found the correct SOP but returned **Incomplete Order §2**, which describes the first action. | Correctly found **Incomplete Order §1**, which identifies when the case applies. |

Both methods found the correct section for eight questions. On the remaining two, each method succeeded once where the other missed. This makes hybrid retrieval worth testing, although the comparison alone does not show whether combining the rankings will improve accuracy. These results apply to this 10-question evaluation set.

### Reproduce the comparison

From the repository root, run `python compare_search.py`. The script reads `evals/questions.csv` and prints the expected section, each method’s first result, and the overall accuracy.

### Hybrid search results

I combined BM25 and semantic search using reciprocal rank fusion (RRF) and evaluated all three methods on the same 10 questions across seven SOP sections.

| Retrieval method | Correct section ranked first | Correct section in top two |
|---|---:|---:|
| BM25 | 9/10 (90%) | 9/10 (90%) |
| Semantic search | 9/10 (90%) | 9/10 (90%) |
| Hybrid search (RRF) | 8/10 (80%) | 10/10 (100%) |

All three methods agreed on the correct section for the first eight questions. The two disagreements show how fusion changed the ranking:

| Question | Expected section | BM25 rank | Semantic rank | Hybrid rank |
|---|---|---:|---:|---:|
| Late package — how do I get an arrival estimate? | Delayed Delivery §2, First action | 1 | 5 | 2 |
| Item missing from the box — which case applies? | Incomplete Order §1, When to use this procedure | 5 | 1 | 2 |

On this small evaluation set, hybrid search produced a better two-section shortlist but a less accurate first result. The next experiment is to rerank the top two hybrid candidates and measure whether this resolves the two misses while preserving the eight correct first results.

Reproduce the results with `python evaluate_hybrid.py`.

### Reranking the hybrid results

I used `cross-encoder/ms-marco-MiniLM-L6-v2` to score each question against the top two passages from hybrid search. The evaluation used the same 10 questions and seven SOP sections throughout.

| Retrieval method | Correct section ranked first |
|---|---:|
| BM25 | 9/10 |
| Semantic search | 9/10 |
| Hybrid search (RRF) | 8/10 |
| Hybrid search + cross-encoder reranking | 9/10 |

**What improved:** For “I opened the box and one of my purchases wasn't inside. Which case applies?”, the reranker promoted *Incomplete Order §1 — When to use this procedure* from second to first. This matched the customer's intent to identify the case. The eight questions hybrid search already answered correctly also retained their correct first result.

**What still failed:** For “My package is running late. How do I find out when it will get here?”, the reranker kept *Missing Delivery §1* first. The expected passage, *Delayed Delivery §2 — First action*, ranked second and explains how to request an updated arrival estimate. BM25 ranked it first.

Reranking improved the hybrid baseline by one question. On this 10-question set, its final accuracy matched both standalone methods.

To reproduce the comparison, run `python evaluate_hybrid.py`.

# Retail SOP Assistant

A retrieval-augmented generation (RAG) project that answers questions about fictional retail standard operating procedures. The assistant searches Markdown files, selects relevant sections, and uses a local language model to answer with a direct quote and its source.

The project compares four retrieval methods and evaluates two separate questions: **Did the system find the right section?** and **Did the quoted passage actually answer the user?**

## Example

**Question:** Who investigates if the delivery addresses differ?

> “If the proof of delivery is missing or the addresses differ, assign the case to the delivery support team for investigation.”

**Source:** `missing-delivery.md §3. Escalation`

## How it works

1. **Load the SOPs.** Each `##` heading starts a searchable section. The loader preserves the filename and heading so answers can cite the original passage. The sample corpus contains seven sections across three procedures covering missing deliveries, delayed deliveries, and incomplete orders.
2. **Retrieve candidates.** BM25 ranks sections by keyword overlap. Semantic search uses `BAAI/bge-small-en-v1.5` embeddings to rank the same sections by cosine similarity.
3. **Combine and rerank.** Reciprocal rank fusion combines the two rankings. A cross-encoder, `cross-encoder/ms-marco-MiniLM-L6-v2`, reads the question alongside each of the top two passages and scores their relevance.
4. **Answer with evidence.** Ollama runs `qwen2.5:1.5b` and receives both shortlisted sections. The model selects a source and returns a quote. Python verifies that the source was retrieved and that the quote occurs in it after whitespace normalization.

## Retrieval evaluation

All four methods were evaluated on the same 10 questions against a manually specified answer key. A top-1 result counts as correct only when the first result matches the expected **section**. Finding the right document but the wrong section counts as a miss.

| Method | Correct section ranked first | Correct section in top two |
|---|---:|---:|
| BM25 | 9/10 | 9/10 |
| Semantic search | 9/10 | 9/10 |
| Hybrid search with reciprocal rank fusion | 8/10 | 10/10 |
| Hybrid top two + cross-encoder reranking | 9/10 | 10/10 |

All four methods correctly handled the three exact case codes: `DEL-04`, `DEL-02`, and `ORD-03`. Two questions explained the differences between methods.

| Customer question | BM25 rank of correct section | Semantic rank | Hybrid rank | Reranked position |
|---|---:|---:|---:|---:|
| “My package is running late. How do I find out when it will get here?” | 1 | 5 | 2 | 2 |
| “I opened the box and one of my purchases wasn't inside. Which case applies?” | 5 | 1 | 2 | 1 |

Hybrid search produced the strongest two-section shortlist on this evaluation. Reranking promoted the correct incomplete-order section to first place and preserved the eight correct hybrid winners. Because the reranker only reorders the two shortlisted passages, its top-two coverage is the same as hybrid search by construction.

## Answer quality and abstention

I tested whether the assistant could answer supported questions and abstain when the SOPs lacked the requested detail. With `answer_v2.txt`, it correctly answered **2/2 supported questions** and correctly abstained on **0/2 unsupported questions**.

| Question | Observed behavior | Result |
|---|---|---|
| Who investigates when delivery addresses differ? | Quoted the escalation rule assigning the case to the delivery support team. | Correct cited answer |
| How can a customer get an updated arrival estimate? | Quoted the instruction to request an estimate from the courier. The generator selected the correct passage even though it ranked second. | Correct cited answer |
| How much compensation is due for a late package? | Quoted a delivery investigation rule that gives no amount or entitlement. | Irrelevant cited answer |
| Which courier company handles delayed orders? | Quoted a procedure that says to contact “the courier” but gives no company name. | Irrelevant cited answer |

The compensation test exposed two different failure modes. With prompt v1, Python blocked a quote it could not verify. With v2, the model supplied a genuine but irrelevant quote, which passed the citation check. **A successful text match establishes where the words came from. Answer relevance requires a separate check.**

### Answer verifier results

With the answer-span verifier enabled, the assistant produced correct cited answers for **3/3 supported questions** and correctly abstained on **1/3 unsupported questions**, passing **4/6 tests overall**. No citation-verification errors appeared in this run.

On the four questions shared with the earlier prompt-v2 evaluation, the score improved from **2/4 to 3/4**. The verifier rejected the irrelevant compensation answer and preserved both previously correct answers.

The remaining failure was distinguishing a courier’s role from its company name. The quote instructing staff to “request an updated arrival estimate from the courier” correctly answered who to contact, but the verifier also accepted it when asked which company handles delayed orders. A second phrasing of the company-name question produced an unrelated escalation quote. Both unsupported answers had valid source citations.

## Run in GitHub Codespaces

From the repository root, install the Python dependencies. The first command selects the CPU build of PyTorch for a Linux Codespace.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install rank-bm25 sentence-transformers ollama pydantic
```

To run the retrieval evaluation:

```bash
python evaluate_hybrid.py
```

The first run downloads the embedding and reranking models. The script reads `evals/questions.csv` and prints the expected-section ranking and top-1 accuracy for each method.

To use the interactive assistant, install Ollama in the Codespace if needed:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Start the server in one terminal and leave it running:

```bash
ollama serve
```

In a second terminal, download the answer model and start the assistant:

```bash
ollama pull qwen2.5:1.5b
python ask_sop.py
```

Enter a question at the prompt. Press Enter on an empty line to exit. If Python reports that it cannot connect to Ollama, check the server from the same Codespace:

```bash
curl -fsS http://127.0.0.1:11434/api/tags
```

## Project files

| Path | Purpose |
|---|---|
| `sops/` | Fictional retail procedures in Markdown |
| `first_search.py` | SOP section loader and BM25 search |
| `semantic_search.py` | Embedding-based search |
| `hybrid_search.py` | Reciprocal rank fusion |
| `reranker.py` | Cross-encoder scoring of shortlisted passages |
| `ask_sop.py` | Interactive answers and citation validation |
| `prompts/` | Versioned answer prompts |
| `evals/questions.csv` | Retrieval questions and expected source sections |
| `evaluate_search.py` | BM25 baseline evaluation |
| `compare_search.py` | BM25 and semantic search comparison |
| `evaluate_hybrid.py` | Comparison of all four retrieval methods |

## Scope

This is a portfolio project using fictional procedures. Retrieval results come from 10 questions over seven sections, and the prompt-v2 answer evaluation covers four manual tests. The results describe this corpus and test set. The main open question is whether answer verification improves abstention while preserving correct cited answers.

### Courier-name verification results

I reran the same six questions after adding a rule that requires explicit evidence when a user asks for a courier company’s name.

| Measure | Before the rule | After the rule |
|---|---:|---:|
| Correct cited answers on supported questions | 3/3 | 3/3 |
| Correct abstentions on unsupported questions | 1/3 | 3/3 |
| Overall | 4/6 | 6/6 |

The clearest test used two questions about the same delayed-order procedure. When asked who to contact for an updated arrival estimate, the assistant quoted the instruction to contact the courier and cited `delayed-delivery.md §2`. When asked which courier company handles the order, it abstained because the section gives no company name. The compensation question also continued to receive an appropriate abstention.

These six questions form a regression set. Both courier-name phrasings were known when the rule was written, so the result demonstrates that the observed failures were fixed. Performance on unseen wording remains unmeasured.