"""Regenerate data/eval_questions.jsonl from the team's own questions.

The question wording comes from data/questions.txt (written by team members)
plus the 4 examples from our proposal. This script adds what the pipeline
needs: a q_type, a q_id, and the relevant_doc_ids labels.

Labels are either a hand-checked list of doc_ids or a rule over the corpus,
recorded in `label_rule` so anyone can re-check it:

    ("wiki", "Recipes using tilapia")      docs in that wiki category
    ("time", "soup", "<", 30)              infobox category ILIKE + parsed time
    ("sql", "<WHERE clause>")              any condition over documents d and
                                           the whole-recipe chunk text w.text

Questions with no exact match in the corpus carry a `label_note` and are kept
as "can't find it" tests: they are labeled with the closest recipes, and the
right answer says the recipe is not in the cookbook.

    uv run python scripts/team_questions.py && uv run python -m recipe_rag.build --questions-only
"""

import json
from pathlib import Path

from recipe_rag.db import connect

ROOT = Path(__file__).resolve().parent.parent
PROP = "Team (proposal example)"
NYLA = "Nyla Upal"
WISSAL = "Wissal Khlouf"

CHOCOLATE_CAKES = [
    "Atomic_Fudge_Cake", "Bête_Noire_(Flourless_Chocolate_Cake)", "Black_Forest_Cake", "Black_Forest_Torte",
    "Chocolate_Cake_with_Coconut_Topping_(Vegan)", "Chocolate_Marmalade_Layer_Cake",
    "Chocolate_Mousse_Cake_(Vegan)", "Chocolate_Orbit_Cake", "Chocolate_Zucchini_Cake", "Flourless_Chocolate_Cake",
    "Mexican_Chocolate_Cake_with_Mocha_Buttercream", "Sachertorte", "Sachertorte_(Duramecho_Version)",
    "Sachertorte_(Original_Version)", "Schwarzwälder_Kirschtorte_(Black_Forest_Cake)",
    "Schwarzwälder_Kirschtorte_(Black_Forest_Cake)_II", "Valentine's_Day_Chocolate_Cake",
    "Whole-Wheat_Chocolate_Cake_with_Nuts"]
CUSTARDS = [
    "Baked_Custard", "Boiled_Custard", "Crème_Anglaise", "Crème_Brûlée_I", "Crème_Brûlée_II", "Crème_Brûlée_III",
    "Crème_Pâtissière", "Custard_Pie", "Dominican_Flan", "Flan_Patissier", "Flan_de_Queso_(Cream_Cheese_Flan)",
    "Herrencreme_(German_Custard_Dessert)", "Khanom_Mo_Keang_(Thai_Custard)",
    "Mató_de_Pedralbes_(Spanish_Maize_Custard)", "Nigerian_Custard", "Spanish_Flan", "Spiced_Crème_Caramel",
    "Watalappam_(Sri_Lankan_Coconut_Custard)"]

# (q_id, question, q_type, label, author, note)
#   label: a list of doc_ids (hand-checked) or a rule tuple (see module docstring)
QUESTIONS = [
    # ---------------- proposal examples
    ("prop-01", "How do I make Nigerian mashed taro?", "lookup", ["Ebiripo_(Nigerian_Mashed_Taro)"], PROP, None),
    ("prop-02", "What oven temperature does the corn soufflé use?", "procedure", ["Corny_Soufflé"], PROP, None),
    ("prop-03", "What can I make with cassava flakes?", "ingredient",
     ["Abacha", "Abacha_Mmiri_(Soaked_Cassava_Flakes)", "African_Salad_II", "Eba_(Cassava_Flake_Swallow)",
      "Eba_with_Efo_Gbure_(Cassava_Flake_Swallow_with_Waterleaf_Soup)"], PROP, None),
    ("prop-04", "Show me soup under 30 minutes", "constrained", ("time", "soup", "<", 30), PROP, None),

    # ---------------- Nyla Upal
    ("nu-01", "How do you make Arroz con pollo?", "lookup", ["Arroz_con_Pollo_(Rice_and_Chicken)"], NYLA, None),
    ("nu-02", "Does chicken salad need kale?", "lookup", ("sql", "d.title ILIKE '%chicken%salad%'"), NYLA,
     "No chicken salad recipe uses kale; the expected answer is 'no'."),
    ("nu-03", "What oven temperature do you bake chocolate cake in?", "procedure", CHOCOLATE_CAKES, NYLA, None),
    ("nu-04", "How many ingredients are in vegetable pie?", "procedure",
     ("sql", "d.title ILIKE '%vegetable%pie%'"), NYLA, None),
    ("nu-05", "Where is Ayran popular?", "procedure", ["Ayran_(Turkish_Yogurt_Drink)"], NYLA, None),
    ("nu-06", "I have an egg; how should I cook it?", "ingredient", ("sql", "d.category = 'Egg recipes'"), NYLA, None),
    ("nu-07", "How much sugar should I get for custard?", "procedure", CUSTARDS, NYLA, None),
    ("nu-08", "How difficult is baked oatmeal?", "procedure", ["Baked_Oatmeal"], NYLA, None),
    ("nu-09", "What ingredients are commonly used with tilapia?", "ingredient",
     ("wiki", "Recipes using tilapia"), NYLA, None),
    ("nu-10", "How long would it take to make Baozi?", "procedure",
     ["Baozi_(Steamed_Yeasted_Dumplings)", "Mushroom_Bao_Buns", "Steamed_Buns_with_BBQ_Pork",
      "Steamed_Tuna_Bao_Buns"], NYLA, None),
    ("nu-11", "How do you prepare the ginger for traditional chai?", "procedure",
     ("sql", "d.title ILIKE '%chai%' AND w.text ILIKE '%ginger%'"), NYLA, None),
    ("nu-12", "What do I need to make cooked mashed beans?", "lookup",
     ["Ewa_Aganyin_(Togolese_Mashed_Beans_and_Special_Sauce)", "Nigerian_Ewa_Agoyin"], NYLA, None),
    ("nu-13", "What kind of beef is used for beef broth and stock?", "procedure", ["Beef_Stock"], NYLA, None),
    ("nu-14", "I have eggs and rice; what should I make?", "ingredient",
     ("sql", "list_contains(d.categories, 'Recipes using egg') AND list_contains(d.categories, 'Recipes using rice')"),
     NYLA, None),
    ("nu-15", "How much yogurt do you need for biryani?", "procedure",
     ("sql", "d.title ILIKE '%biryani%' AND (w.text ILIKE '%yogurt%' OR w.text ILIKE '%yoghurt%' "
             "OR w.text ILIKE '%curd%' OR w.text ILIKE '%dahi%')"), NYLA, None),
    ("nu-16", "What is a Nigerian food with Taro?", "ingredient",
     ("sql", "(list_contains(d.categories, 'Recipes using taro') OR d.title ILIKE '%taro%' OR d.title ILIKE '%cocoyam%') "
             "AND (d.category ILIKE '%nigeria%' OR array_to_string(d.categories, '|') ILIKE '%nigeria%')"), NYLA, None),
    ("nu-17", "Find me a recipe that serves 1", "constrained",
     ("sql", r"regexp_matches(coalesce(d.servings, ''), '^\s*(1|one)(\s*(serving|person|portion|cup|glass|sandwich"
             r"|bowl|drink|pizza|omelette|burger|wrap)s?)?\s*$', 'i')"), NYLA,
     "The retrieval filter does not read servings, so this tests similarity alone."),
    ("nu-18", "I have to cook ground beef for my family of 4; what should I make?", "constrained",
     ("sql", r"list_contains(d.categories, 'Recipes using ground beef') "
             r"AND regexp_matches(coalesce(d.servings, ''), '(^|\D)4(\D|$)')"), NYLA,
     "The retrieval filter does not read servings, so this tests similarity alone."),
    ("nu-19", "How many apples should I peel for pie?", "procedure",
     ["Apple_Pie_I", "Apple_Pie_II", "Classic_American_Apple_Pie", "Fried_Apple_Pies", "Tarte_Tatin"], NYLA, None),
    ("nu-20", "Can I have some Brazilian recipes?", "constrained", ("wiki", "Brazilian recipes"), NYLA, None),
    ("nu-21", "Can you make waffles vegetarian?", "lookup",
     ["Breakfast_Waffles", "Breakfast_Waffles_(Gluten-Free)", "Oatmeal_Banana_Waffle", "Thin_Waffles", "Waffles",
      "Whole_Wheat_Waffles"], NYLA, None),
    ("nu-22", "Is there a salad recipe that I can leave overnight?", "constrained",
     ("sql", "d.category ILIKE '%salad%' AND d.category NOT ILIKE '%dressing%' AND w.text ILIKE '%overnight%'"),
     NYLA, None),

    # ---------------- Wissal Khlouf
    ("wk-01", "Can I make mayonnaise with no eggs?", "lookup", ["Mayonnaise_(Vegan)"], WISSAL, None),
    ("wk-02", "How long should I let the bread dough rise?", "procedure",
     ("sql", "d.category = 'Bread recipes' AND (w.text ILIKE '%rise%' OR w.text ILIKE '%proof%')"), WISSAL, None),
    ("wk-03", "What soup could I make in under 30 minutes?", "constrained", ("time", "soup", "<", 30), WISSAL, None),
    ("wk-04", "I want something sweet for breakfast that has bananas.", "ingredient",
     ("sql", "list_contains(d.categories, 'Recipes using banana') AND (d.category ILIKE '%breakfast%' "
             "OR list_contains(d.categories, 'Breakfast recipes') OR d.category ILIKE '%pancake%' "
             "OR d.category ILIKE '%waffle%')"), WISSAL, None),
    ("wk-05", "What are some recipes that are no bake?", "constrained",
     ("sql", "d.title ILIKE '%no-bake%' OR d.title ILIKE '%no bake%'"), WISSAL, None),
    ("wk-06", "What is in fried rice?", "lookup",
     ("sql", "d.title ILIKE '%fried rice%' AND d.doc_id NOT LIKE 'Arancini%'"), WISSAL, None),
    ("wk-07", "Vegan Thanksgiving dinner recipes.", "constrained",
     ("sql", "list_contains(d.categories, 'Thanksgiving recipes') AND list_contains(d.categories, 'Vegetarian recipes')"),
     WISSAL, "NO EXACT MATCH: no Thanksgiving recipe in the corpus is vegan. Kept as a 'can't find it' test "
             "(decided Dec 6): the right answer says no vegan Thanksgiving recipe exists. Labeled with the "
             "closest recipes, the vegetarian Thanksgiving ones (both pumpkin pies, which contain egg)."),
    ("wk-08", "What is a recipe for Moroccan chickpea stew?", "lookup",
     ["Chickpea_Stew", "Garbanzo_Bean_Stew", "Tagine"], WISSAL,
     "NO EXACT MATCH: the corpus has no Moroccan chickpea stew. Kept as a 'can't find it' test (decided Dec 6): "
     "the right answer says the recipe is not in the cookbook. Labeled with the closest recipes, the two "
     "chickpea stews and the (meat) Moroccan tagine."),
]

WHOLE = ("documents d JOIN chunks w ON w.doc_id = d.doc_id AND w.chunk_config = 'whole'")


def resolve(con, label) -> tuple[list[str], str | None]:
    if isinstance(label, list):
        return label, None
    kind = label[0]
    if kind == "wiki":
        sql, params, txt = "list_contains(d.categories, ?)", [label[1]], f"wiki category '{label[1]}'"
    elif kind == "time":
        _, cat, op, mins = label
        sql, params = f"d.category ILIKE ? AND d.total_minutes {op} ?", [f"%{cat}%", mins]
        txt = f"category ILIKE '%{cat}%' AND total_minutes {op} {mins}"
    elif kind == "sql":
        sql, params, txt = label[1], [], label[1]
    else:
        raise ValueError(label)
    rows = con.execute(f"SELECT DISTINCT d.doc_id FROM {WHOLE} WHERE {sql} ORDER BY 1", params).fetchall()
    return [d for (d,) in rows], txt


def main():
    con = connect(read_only=True)
    known = {d for (d,) in con.execute("SELECT doc_id FROM documents").fetchall()}
    ids = [q[0] for q in QUESTIONS]
    assert len(ids) == len(set(ids)), "duplicate q_id"
    out = []
    for q_id, text, q_type, label, author, note in QUESTIONS:
        rel, rule_txt = resolve(con, label)
        missing = [d for d in rel if d not in known]
        assert rel and not missing, (q_id, rel, missing)
        row = {"q_id": q_id, "question": text, "q_type": q_type, "relevant_doc_ids": rel, "author": author}
        if rule_txt:
            row["label_rule"] = rule_txt
        if note:
            row["label_note"] = note
        out.append(row)
        print(f"{q_id:8s} {q_type:11s} {len(rel):3d} relevant  {text}{'  [!]' if note and 'NO EXACT' in note else ''}")
    path = ROOT / "data" / "eval_questions.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} questions -> {path}")


if __name__ == "__main__":
    main()
