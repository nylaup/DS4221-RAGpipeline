# RAG over Recipes

DS 4221 final project. Wissal Khlouf, Liam Ward, Nyla Upal, Kalenga Mumba.

Ask a cooking question and get an answer grounded in the Wikibooks Cookbook (about 3,800 recipes, CC BY-SA 4.0), with citations to the chunks the answer came from.

```
uv run python -m recipe_rag ask "What oven temperature does the corn soufflé use?"
```

## Reproduce from scratch

Needs Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                   # install dependencies
uv run python -m recipe_rag.fetch         # corpus snapshot (skipped: already in data/raw/)
uv run python -m recipe_rag.build --fresh # tables, chunks, embeddings, IVF indexes (~5 min on a laptop CPU)
uv run pytest -q                          # unit tests (index == Lab 9 reference, parsing, filters)
```

To generate answers, point the pipeline at an OpenAI-compatible endpoint. That can be the course endpoint or a local Ollama:

```bash
export LLM_BASE_URL=...   # course endpoint, or http://localhost:11434/v1
export LLM_API_KEY=...    # anything for Ollama
export LLM_MODEL=...      # e.g. the course Gemma 4 E4B id, or gemma4:e4b
```

Without these variables, `ask` runs in echo mode and prints the prompt it would send.

## Commands

| Command | What it does |
|---|---|
| `python -m recipe_rag ask "<q>"` | retrieve the top 5 chunks, generate an answer, list the cited recipes |
| `python -m recipe_rag search "<q>"` | retrieval only: the top-k chunks with scores and latency |
| `python -m recipe_rag find <term>` | keyword search over titles, categories, and text, for **labeling** `relevant_doc_ids` |
| `python -m recipe_rag export-partner [q_ids…]` | writes `results/partner_swap.json` for the question swap |
| `python -m recipe_rag.build --questions-only` | reload the eval question files into DuckDB |
| `python -m recipe_rag.evaluate retrieval` | recall@k and MRR (k = 1, 5, 10) for every configuration |
| `python -m recipe_rag.evaluate ann` | IVF probe sweep: recall, comparisons, latency, and QPS against brute force |
| `python -m recipe_rag.evaluate answers` | generate answers, score them with an LLM judge, and write a spot-check sheet |

Retrieval options are `--config section|whole`, `--dim 384|64`, `--index ivf|brute`, `--probe N`, and `--no-filter`.

## Architecture

```
data/raw/cookbook.jsonl.gz      frozen snapshot (MediaWiki API, Category:Recipes, revision ids kept)
        │  wikitext.py          our parser: infobox, sections, categories, markup cleanup, time → minutes
        ▼
documents ──► chunk.py          'whole' (1/recipe) or 'section' (per heading, title-prefixed, ≤180 words)
        ▼
chunks ──► embed.py             all-MiniLM-L6-v2, 384-d unit vectors  ──► PCA → 64-d copy
        ▼
data/vectors/*.npy ──► index.py IVF (k-means lists, probe P nearest) | BruteForce baseline
        ▼
retrieve.py                     top-k chunks; for constrained questions, a DuckDB-metadata filter mask
        ▼
generate.py                     prompt with chunk ids → LLM → citations parsed → joined to documents
```

**Tables (DuckDB, `data/recipes.duckdb`, schema in `recipe_rag/db.py`):**

- `documents`: PK `doc_id` (page slug).
- `chunks`: PK `chunk_id = doc_id:revision:config:ordinal`, FK `doc_id`.
- `embeddings`: PK `(chunk_id, model)`, FK `chunk_id`. It stores `vec_row` (the row in the `.npy` file) and `centroid_id` (the IVF list). The vectors themselves live in the index files, which the spec allows.
- `eval_questions`: PK `q_id`. The build checks that every `relevant_doc_ids` entry exists in `documents`.

**The index is our Lab 9 microvector.** `recipe_rag/microvector_reference.py` is the Lab 9 file, unchanged. `recipe_rag/index.py` runs the same algorithm in NumPy: the same seeded k-means, the same assignment, the same probe order, the same tie-breaking, and the same comparison counting. `tests/test_pipeline.py` checks that both return identical results. We ported it because pure-Python k-means over about 15k × 384 vectors takes hours.

## Evaluation questions

Questions live in `data/eval_questions.jsonl` (ours) and `data/partner_questions.jsonl` (the partner team's), one JSON object per line:

```json
{"q_id": "lw-03", "question": "...", "q_type": "lookup|procedure|ingredient|constrained", "relevant_doc_ids": ["Corn_Soufflé"], "author": "Liam Ward"}
```

Use `python -m recipe_rag find <term>` to find **every** recipe that should count as relevant. After editing either file, run `build --questions-only`.

**Status (Dec 3): 34 team questions loaded; partner questions pending.**

- **Ours:** 30 questions written by team members (22 by Nyla, 8 by Wissal; wording in `data/questions.txt`) plus the 4 proposal examples. `scripts/team_questions.py` adds a type, an id and labels to each, and writes `data/eval_questions.jsonl`. To change a question or its labels, edit that script and re-run it: `uv run python scripts/team_questions.py && uv run python -m recipe_rag.build --questions-only`. The AI-written drafts are gone.
- **Partner team:** not received yet. When it arrives, save it as `data/partner_questions.jsonl` (same format; `source_team` is set to `partner` on load), check that every `relevant_doc_ids` entry exists (the build stops if not), then run `build --questions-only` and `evaluate retrieval`. Results get a `team:partner` group automatically.
- **Two questions have no exact match in the corpus** and carry a `label_note`: *wk-07* "Vegan Thanksgiving dinner recipes" (no Thanksgiving recipe is vegan) and *wk-08* "Moroccan chickpea stew" (none exists). They are labeled with the closest recipes for now. Their author should decide whether to keep them as "can't find it" tests, relabel them, or replace them.

Mix: 12 procedure, 8 lookup, 8 constrained, 6 ingredient.

How labels are made (every rule is stored in `label_rule`):

- **Lookup and procedure:** a hand-checked list, or a title/text rule where the question covers a whole family (e.g. every chocolate cake, every chai that uses ginger). Every variant of a recipe counts.
- **Ingredient:** the wiki category "Recipes using X", or an intersection of them ("eggs and rice"). These categories are incomplete: *Plain_Kefir* is not in "Recipes using kefir".
- **Constrained:** an SQL rule over infobox metadata: category and parsed time, servings, wiki cuisine category, or a title/text match ("no-bake", "overnight"). The retrieval filter only reads **time and category**, so questions about servings, cuisine, or "no-bake" test similarity alone. Where the filter does apply, it reads the same metadata as the labels, so filtered precision is optimistic by construction. Say so in the report.
- **Large label sets cap recall@10.** "Find me a recipe that serves 1" has 108 relevant recipes, so its recall@10 can be at most 0.09. Read recall alongside precision and MRR.

## Results so far (Dec 3, 34 team questions, partner questions not yet in)

Full tables, broken down by question type, are in `results/`: `retrieval_summary.md`, `retrieval_per_question.csv`, and `ann_sweep.md`.

**Retrieval quality (doc level):**

| config | recall@5 | recall@10 | precision@5 | MRR@10 |
|---|---|---|---|---|
| whole / 384d / brute | **0.435** | 0.526 | **0.441** | 0.753 |
| **section / 384d / brute** | 0.406 | **0.539** | 0.429 | **0.754** |
| section / 64d / brute | 0.346 | 0.448 | 0.359 | 0.707 |
| whole / 64d / brute | 0.387 | 0.461 | 0.371 | 0.650 |
| section / 384d / IVF probe 8 | 0.344 | 0.448 | 0.353 | 0.689 |
| section / 64d / IVF probe 8 | 0.317 | 0.421 | 0.329 | 0.676 |
| section / 384d / brute, **no filter** | 0.389 | 0.505 | 0.371 | 0.695 |

**By type, MRR@10 (whole vs section, 384d brute):** procedure 0.958 vs 0.788, lookup 0.762 vs 0.833, ingredient 0.792 vs 0.917, constrained 0.408 vs 0.500.

**IVF vs brute force (section chunks, 384d, 334 queries, chunk-level recall@10):**

| index | comparisons / query | ms / query | recall@10 |
|---|---|---|---|
| brute force | 13,985 | 1.14 | 1.000 |
| IVF, 118 lists, probe 1 | 260 | 0.04 | 0.459 |
| IVF, probe 4 | 677 | 0.14 | 0.731 |
| IVF, probe 8 | 1,235 | 0.29 | 0.824 |
| IVF, probe 16 | 2,329 | 0.60 | 0.899 |
| IVF, probe 32 | 4,413 | 1.30 | 0.954 |

**Observations to develop in the report:**

- **Section vs whole is now a tie overall, and it depends on the question type.** On the earlier draft questions, section chunks clearly won. On the team's questions, the two are even (MRR@10 0.754 vs 0.753). Section chunks win on lookup, ingredient and constrained questions. Whole recipes win on procedure questions (0.958 vs 0.788). Our procedure questions often span a family of recipes ("what temperature for chocolate cake"), where the whole-recipe vector matches the dish better than any single section does.
- **Truncation:** 64% of whole-recipe chunks are longer than MiniLM's 256-token limit, so the model never sees the end of the procedure. This is still why section chunks find the exact step on single-recipe questions (see the thumbprint-cookie demo).
- **Constrained questions need the metadata filter.** With it, recall@10 on that type is 0.278 and precision@10 is 0.40. Without it, they are 0.131 and 0.15. Similarity alone cannot express "under 30 minutes".
- **The filter's reach is narrow.** It reads only time and category, and only 1,455 of 3,801 recipes list a time. Team questions about servings, cuisine or "no-bake" fall outside it.
- **Sub-word confusion (seen in testing):** "What recipes use agar?" retrieves *Agidi* and *Agbalumo*, because MiniLM matches word pieces of rare words.
- **IVF speed:** at 14k vectors, one NumPy matrix product is already about 1 ms. IVF wins clearly on comparisons, but in wall-clock time only at probe ≤ 16. Its advantage grows with corpus size.
- **Answer quality has not been measured yet.** We never received the course endpoint, but generation works with a local Ollama model (`LLM_MODEL=llama3.2:3b`). Run `evaluate answers` with it.
