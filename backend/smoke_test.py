"""Offline smoke test: ingestion + storage, no LLM/embedding calls."""
import os
import shutil
from pathlib import Path

os.environ["DATA_DIR"] = "./data_smoke"
os.environ["ESSAYS_DIR"] = "../pg_essays/text"
os.environ.setdefault("ANTHROPIC_API_KEY", "smoke-test")
os.environ.setdefault("OPENAI_API_KEY", "smoke-test")

from app.config import (
    PASSAGES_DB, KG_DB, ESSAYS_DIR,
    EXTRACTION_PROMPT_PATH, PREDICATE_VOCAB_PATH,
)
from app.schema import write_initial_artifacts
from app.ingest import iter_essays, chunk_essay
from app.storage import passages as ps
from app.storage import kg as kgs


def main():
    print(f"essays dir: {ESSAYS_DIR}")
    write_initial_artifacts(EXTRACTION_PROMPT_PATH, PREDICATE_VOCAB_PATH)
    ps.init_db(PASSAGES_DB)
    kgs.init_kg(KG_DB)

    n_essays = 0
    n_chunks = 0
    for essay in iter_essays(ESSAYS_DIR):
        chunks = chunk_essay(essay)
        split = "train" if hash(essay.slug) % 5 != 0 else "test"
        ps.upsert_essay(PASSAGES_DB, essay.slug, essay.title, essay.date,
                        essay.url, essay.body, len(chunks), split)
        ps.upsert_chunks(PASSAGES_DB, chunks)
        kgs.upsert_essay(KG_DB, essay.slug, essay.title, essay.date, essay.url)
        for c in chunks:
            kgs.upsert_passage(KG_DB, {
                "id": c.id, "essay_slug": c.essay_slug,
                "paragraph_idx": c.paragraph_idx,
                "char_start": c.char_start, "char_end": c.char_end,
                "text": c.text,
            })
        n_essays += 1
        n_chunks += len(chunks)
        if n_essays % 25 == 0:
            print(f"  {n_essays} essays, {n_chunks} chunks")

    print()
    print("passage stats:", ps.stats(PASSAGES_DB))
    print("kg stats:     ", kgs.kg_stats(KG_DB))

    train_chunks = ps.all_chunks(PASSAGES_DB, split="train")
    test_chunks = ps.all_chunks(PASSAGES_DB, split="test")
    print(f"train chunks: {len(train_chunks)} | test chunks: {len(test_chunks)}")

    rows = ps.search_lexical(PASSAGES_DB, "default alive", k=5)
    print(f"\nlexical search 'default alive':")
    for r in rows:
        print(f"  [{r['id']}] {r['text'][:80]}...")

    fake_principle = {
        "id": "P_default_alive",
        "name": "Default Alive vs Default Dead",
        "description": "Project current revenue at current growth and check whether it crosses burn before runway runs out.",
        "abstraction": "tactical",
        "formal": "default_alive(S) :- has_revenue(S), monthly_growth(S, G), runway_months(S, R), monthly_burn(S, B), reachable(G, B, R).",
        "formal_kind": "asp",
        "anchors": [{"passage_id": "aord:p0", "quote": "Assuming their expenses remain constant"}],
        "conditions": [{"description": "startup is past 8-9 months", "formal": ""}],
        "exceptions": [],
        "concepts": ["fundraising", "runway"],
    }
    kgs.upsert_principle(KG_DB, fake_principle, iteration=0)
    full = kgs.get_principle_full(KG_DB, "P_default_alive")
    print(f"\nupserted principle, anchors: {len(full['anchors'])}, conditions: {len(full['conditions'])}")

    from app.solvers import asp, smt
    print(f"\nclingo: {asp.HAS_CLINGO}  z3: {smt.HAS_Z3}")
    if asp.HAS_CLINGO:
        r = asp.solve("a :- b. b. #show a/0.")
        print(f"  asp solve: sat={r.satisfiable} models={r.models}")
    if smt.HAS_Z3:
        sat, st = smt.check_satisfiable(["(declare-const x Int) (assert (> x 5))"])
        print(f"  z3 check: sat={sat} {st}")

    shutil.rmtree("./data_smoke", ignore_errors=True)
    print("\nOK — smoke test passed.")


if __name__ == "__main__":
    main()
