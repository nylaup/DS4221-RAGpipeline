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
| `python -m recipe_rag.evaluate answers [--config --dim --index --probe]` | generate answers, score them with an LLM judge, and write a spot-check sheet (default retrieval: section/384d/IVF probe 8) |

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

**Status (Dec 6): 44 questions loaded, 34 ours and 10 from the partner team.**

- **Ours:** 30 questions written by team members (22 by Nyla, 8 by Wissal; wording in `data/questions.txt`) plus the 4 proposal examples. `scripts/team_questions.py` adds a type, an id and labels to each, and writes `data/eval_questions.jsonl`. To change a question or its labels, edit that script and re-run it: `uv run python scripts/team_questions.py && uv run python -m recipe_rag.build --questions-only`. The AI-written drafts are gone.
- **Partner team:** 10 questions received from the question exchange on Dec 6. They are in `data/partner_questions.jsonl` (ids `pt-01`…`pt-10`), and the original paste is in `data/partner_questions_raw.txt`. Each one came with a single target recipe. We mapped its title to a `doc_id` and kept the partner's label as given. We also assigned the `q_type`: 6 procedure, 2 ingredient, 1 lookup, 1 constrained. Two questions carry a `label_note`:
  - *pt-09* "How long do you fry tomatoes for Agidi Jollof": **no exact match**. The corpus has no Agidi Jollof. The closest page, *Agidi (Nigerian Cornstarch Swallow)*, has no tomatoes and no frying. We labeled it with that page and treat the question as a "can't find it" test.
  - *pt-03* "A recipe that requires you to make a reduction": open-ended. Many recipes reduce a liquid, but only *Apple BBQ Sauce* counts as relevant.
- **Three questions are "can't find it" tests** (decided Dec 6). Each carries a `label_note`:
  - *wk-07* "Vegan Thanksgiving dinner recipes": no Thanksgiving recipe in the corpus is vegan.
  - *wk-08* "Moroccan chickpea stew": none exists.
  - *pt-09* "Agidi Jollof", from the partner team: none exists.

  Each is labeled with the closest recipes, so its retrieval score measures whether retrieval finds the nearest dish. For the answer, the correct response is that the recipe is not in the cookbook. The model gives that response on all three.

Mix (ours): 12 procedure, 8 lookup, 8 constrained, 6 ingredient. With the partner's questions: 18 procedure, 9 lookup, 9 constrained, 8 ingredient.

How labels are made (every rule is stored in `label_rule`):

- **Lookup and procedure:** a hand-checked list, or a title/text rule where the question covers a whole family (e.g. every chocolate cake, every chai that uses ginger). Every variant of a recipe counts.
- **Ingredient:** the wiki category "Recipes using X", or an intersection of them ("eggs and rice"). These categories are incomplete: *Plain_Kefir* is not in "Recipes using kefir".
- **Constrained:** an SQL rule over infobox metadata: category and parsed time, servings, wiki cuisine category, or a title/text match ("no-bake", "overnight"). The retrieval filter only reads **time and category**, so questions about servings, cuisine, or "no-bake" test similarity alone. Where the filter does apply, it reads the same metadata as the labels, so filtered precision is optimistic by construction. Say so in the report.
- **Large label sets cap recall@10.** "Find me a recipe that serves 1" has 108 relevant recipes, so its recall@10 can be at most 0.09. Read recall alongside precision and MRR.

## Results so far (Dec 6, 44 questions: 34 ours and 10 from the partner team)

Full tables, broken down by question type, are in `results/`: `retrieval_summary.md`, `retrieval_per_question.csv`, and `ann_sweep.md`.

**Retrieval quality (doc level):**

| config | recall@5 (all) | recall@10 (all) | MRR@10 (all) | MRR@10 ours | MRR@10 partner |
|---|---|---|---|---|---|
| whole / 384d / brute | 0.472 | 0.543 | 0.707 | 0.753 | 0.55 |
| **section / 384d / brute** | **0.495** | **0.598** | **0.753** | **0.754** | **0.75** |
| section / 64d / brute | 0.427 | 0.506 | 0.706 | 0.707 | 0.70 |
| whole / 64d / brute | 0.413 | 0.470 | 0.578 | 0.650 | 0.33 |
| section / 384d / IVF probe 8 | 0.402 | 0.483 | 0.658 | 0.689 | 0.55 |
| section / 64d / IVF probe 8 | 0.359 | 0.439 | 0.636 | 0.676 | 0.50 |
| section / 384d / brute, **no filter** | 0.482 | 0.572 | 0.707 | 0.695 | 0.75 |

Each partner question has exactly one relevant recipe, so its precision@k is at most 1/k. Compare the teams on recall and MRR only.

**By type, MRR@10, all 44 questions (whole vs section, 384d brute):** procedure 0.833 vs 0.748, lookup 0.678 vs 0.796, ingredient 0.719 vs 0.938, constrained 0.474 vs 0.556.

**Partner questions, section / 384d / brute:** 8 of 10 found in the top 5 (7 at rank 1). The misses are *pt-03* "make a reduction" (Apple BBQ Sauce is not in the top 10) and *pt-09* "Agidi Jollof" (the Jollof Rice recipes come back instead, which is the sensible answer to a dish the corpus does not contain).

**IVF vs brute force (section chunks, 384d, 344 queries = 300 synthetic + 44 eval questions, chunk-level recall@10):**

| index | comparisons / query | ms / query | recall@10 |
|---|---|---|---|
| brute force | 13,985 | 1.15 | 1.000 |
| IVF, 118 lists, probe 1 | 260 | 0.05 | 0.459 |
| IVF, probe 4 | 678 | 0.14 | 0.731 |
| IVF, probe 8 | 1,236 | 0.31 | 0.824 |
| IVF, probe 16 | 2,329 | 0.71 | 0.898 |
| IVF, probe 32 | 4,412 | 1.38 | 0.954 |

**Answer quality (Dec 6, 44 questions, section / 384d / brute, top 5, `llama3.2:3b` via Ollama):**

| group | n | correct (Claude review) | correct (LLM judge) | has a valid citation | cites a relevant recipe |
|---|---|---|---|---|---|
| all | 44 | **0.76** | 0.91 | 0.77 | 0.68 |
| ours | 34 | 0.75 | 0.88 | 0.74 | 0.68 |
| partner | 10 | 0.80 | 1.00 | 0.90 | 0.70 |
| procedure | 18 | 0.81 | 0.94 | 0.83 | 0.78 |
| lookup | 9 | 0.78 | 0.89 | 0.67 | 0.67 |
| ingredient | 8 | 1.00 | 0.88 | 1.00 | 0.88 |
| constrained | 9 | 0.44 | 0.89 | 0.56 | 0.33 |

Files: `results/answers.jsonl` (every answer and its citations), `results/answers_summary.md` (LLM judge), `results/answers_review.csv` (per-answer grades, with a note on each), `results/spot_check.csv` (10 answers graded by hand by Liam Ward on Dec 7).

- **The "Claude review" column is not a human grade.** Claude graded each of the 44 answers 1, ½ or 0 against the source recipes. Answers saying a recipe could not be found count as correct only when the corpus really lacks it. The 10-row spot check was graded by hand on Dec 7. Answers without a citation (the two refusals) are marked `NA` for cited. Results:
  - **Human grade: 9 of 10 correct** (the Claude review gives the same 10 answers 0.85).
  - **Agreement with the human grade:** the Claude review agrees on correct for 9 of 10 (it gave *nu-05* a ½ for "Iran and Armenia"; the human counted that as fine). The LLM judge agrees on correct for 8 of 10, on cited for 6 of 8, and on **faithful for only 2 of 10**.
  - Where the judge was wrong: it passed *nu-04*, a wrong refusal; it failed *nu-10* (Baozi, 2 hours, from Mushroom Bao Buns), which the human counted correct because that recipe is in the label set; it called egg waffles non-vegetarian (*nu-21*) and the real "Frosting" section of *pt-07* an invented detail.
- **The LLM judge is not usable on its own.** The judge is the same 3B model grading its own answers. With the first wording of the grading prompt, it scored 32% correct. With the second, it scored 91% on nearly the same answers. The second prompt told the judge that it should not expect the reference ids to be cited and that a justified "not found" is correct. Even so, it passes clear failures: *pt-03*, whose whole answer is "[4] [5]", and *wk-01*, which says mayonnaise needs eggs. Its "faithful" score (0.16) is close to noise. Report the judge as a negative result, not as our accuracy.
- **Numbered citations.** At first, each excerpt in the prompt was labeled with its full chunk id (`Bourbon_Apples:4516764:section:1`). The 3B model invented ids: Bourbon Apples step "4." became `section:4`, and it copied the example id from the instructions. Only 66% of answers had a valid citation. Excerpts are now labeled `[1]`…`[5]` and mapped back to chunk ids. 77% of answers now have a valid citation.
- **The model admits gaps correctly, but also refuses too often.** It refused correctly on all 3 no-match questions (pt-09, wk-07, wk-08). It also refused wrongly 4 times: vegetable pie, baked oatmeal's difficulty, serves 1, soup under 30 minutes. The baked-oatmeal miss shows a gap in section chunking. The infobox line (time, difficulty, servings) appears only in a recipe's first section chunk (`section:0`, the introduction). For that question, retrieval returned Baked Oatmeal's ingredients, procedure and notes, but not `section:0`, so "Difficulty: 2/5" never reached the model. Only 3,675 of 13,985 section chunks contain the infobox line. A likely fix, not yet built or measured, is to prefix the infobox line to every section chunk, then rebuild and re-evaluate.
- **Constrained questions are the weak spot end to end** (0.44 correct). Retrieval already returns the fewest relevant recipes for them, and the model then has to compare times and servings across 5 excerpts.

**Observations to develop in the report:**

- **Section chunks win on the partner's questions, and that settles the overall comparison.** On our own questions, section and whole are even (MRR@10 0.754 vs 0.753). On the partner's, section chunks win clearly (0.75 vs 0.55). Partner questions ask about a single detail of a single recipe: a salmon season in an introduction, a ganache in a frosting section, bourbon in step 4. A section vector matches that detail, while a truncated whole-recipe vector does not. Overall, section chunks now lead (MRR@10 0.753 vs 0.707, recall@10 0.598 vs 0.543).
- **On our own questions, the winner depends on the question type.** Section chunks win on lookup, ingredient and constrained questions. Whole recipes win on procedure questions (0.958 vs 0.788). Our procedure questions often span a family of recipes ("what temperature for chocolate cake"), where the whole-recipe vector matches the dish better than any single section does.
- **Truncation:** 64% of whole-recipe chunks are longer than MiniLM's 256-token limit, so the model never sees the end of the procedure. This is still why section chunks find the exact step on single-recipe questions (see the thumbprint-cookie demo).
- **Constrained questions need the metadata filter.** On all 9 constrained questions, recall@10 is 0.358 with the filter and 0.227 without, and precision@10 is 0.37 vs 0.14. Similarity alone cannot express "under 30 minutes". The partner's one constrained question ("appetizer … caramelizing onions") is found at rank 1 with or without the filter.
- **Technique words without a dish name fail.** "A recipe that requires you to make a reduction" retrieves shortbread and Orange Julius. The word "reduction" alone carries little signal for MiniLM. "Ganache" worked only with section chunks.
- **The filter's reach is narrow.** It reads only time and category, and only 1,455 of 3,801 recipes list a time. Team questions about servings, cuisine or "no-bake" fall outside it.
- **Sub-word confusion (seen in testing):** "What recipes use agar?" retrieves *Agidi* and *Agbalumo*, because MiniLM matches word pieces of rare words.
- **IVF speed:** at 14k vectors, one NumPy matrix product is already about 1 ms. IVF wins clearly on comparisons, but in wall-clock time only at probe ≤ 16. Its advantage grows with corpus size.
- **Answers come from a local model.** We never received the course endpoint, so answers come from `llama3.2:3b` running in Ollama. A larger model would probably reduce the wrong refusals; we have not tested that.
