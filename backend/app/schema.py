"""L2 Knowledge Graph schema and seed predicate vocabulary.

This is the *typed* shape of the consultant's mind. Every Principle has BOTH
a natural-language description and a formal-logic encoding over the closed
predicate vocabulary in PREDICATE_VOCAB_V0.

Predicates can be ADDED or DEPRECATED at runtime by the critic. They are not
renamed or retyped — that would invalidate existing principles. To "rename",
the critic deprecates the old predicate and adds a successor.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


KUZU_SCHEMA_DDL = [
    """
    CREATE NODE TABLE IF NOT EXISTS Essay (
      slug STRING PRIMARY KEY,
      title STRING,
      date STRING,
      url STRING
    )
    """,
    """
    CREATE NODE TABLE IF NOT EXISTS Passage (
      id STRING PRIMARY KEY,
      essay_slug STRING,
      paragraph_idx INT64,
      char_from INT64,
      char_to INT64,
      text STRING
    )
    """,
    """
    CREATE NODE TABLE IF NOT EXISTS Concept (
      name STRING PRIMARY KEY,
      description STRING
    )
    """,
    """
    CREATE NODE TABLE IF NOT EXISTS Principle (
      id STRING PRIMARY KEY,
      name STRING,
      description STRING,
      abstraction STRING,
      formal STRING,
      formal_kind STRING,
      created_iter INT64,
      last_updated_iter INT64,
      status STRING
    )
    """,
    """
    CREATE NODE TABLE IF NOT EXISTS Condition (
      id STRING PRIMARY KEY,
      description STRING,
      formal STRING
    )
    """,
    """
    CREATE NODE TABLE IF NOT EXISTS Exception (
      id STRING PRIMARY KEY,
      description STRING,
      formal STRING
    )
    """,
    """
    CREATE NODE TABLE IF NOT EXISTS Stance (
      id STRING PRIMARY KEY,
      concept STRING,
      claim STRING,
      essay_slug STRING,
      date STRING
    )
    """,
    "CREATE REL TABLE IF NOT EXISTS PASSAGE_OF (FROM Passage TO Essay)",
    "CREATE REL TABLE IF NOT EXISTS ANCHORED_IN (FROM Principle TO Passage, kind STRING, confidence DOUBLE)",
    "CREATE REL TABLE IF NOT EXISTS APPLIES_WHEN (FROM Principle TO Condition)",
    "CREATE REL TABLE IF NOT EXISTS FAILS_WHEN (FROM Principle TO Exception)",
    "CREATE REL TABLE IF NOT EXISTS CONTRADICTS (FROM Principle TO Principle, under STRING, resolved BOOLEAN)",
    "CREATE REL TABLE IF NOT EXISTS REFINES (FROM Principle TO Principle, kind STRING)",
    "CREATE REL TABLE IF NOT EXISTS DEFEASIBLE_DEFAULT (FROM Principle TO Principle, except_when STRING)",
    "CREATE REL TABLE IF NOT EXISTS ABOUT (FROM Principle TO Concept)",
    "CREATE REL TABLE IF NOT EXISTS STANCE_IN (FROM Stance TO Essay)",
]


PREDICATE_VOCAB_V0: dict[str, dict[str, Any]] = {
    "version": 0,
    "notes": (
        "Predicates capture either situation-state or recommended-action. "
        "Add new predicates via the critic when extraction repeatedly hits "
        "principles outside the current vocab. Deprecate predicates by "
        "setting `deprecated: true` — never rename or retype."
    ),
    "predicates": {
        # ---- startup-state ----
        "Stage": {"type": "enum", "values": ["idea", "prototype", "launched", "growing", "scaling", "mature"], "domain": "startup"},
        "HasRevenue": {"type": "bool", "domain": "startup"},
        "MonthlyRevenue": {"type": "number", "unit": "USD", "domain": "startup"},
        "MonthlyGrowth": {"type": "number", "unit": "fraction_per_month", "domain": "startup"},
        "MonthlyBurn": {"type": "number", "unit": "USD", "domain": "startup"},
        "RunwayMonths": {"type": "number", "unit": "months", "domain": "startup"},
        "EmployeeCount": {"type": "number", "unit": "people", "domain": "startup"},
        "HasInvestorDemand": {"type": "bool", "domain": "startup"},
        "IsRaising": {"type": "bool", "domain": "startup"},
        "CanRaise": {"type": "bool", "domain": "startup"},
        "DefaultAlive": {"type": "bool", "derived": True, "domain": "startup"},
        "FatalPinch": {"type": "bool", "derived": True, "domain": "startup"},
        "HasCofounder": {"type": "bool", "domain": "startup"},
        "FounderMarketFit": {"type": "bool", "domain": "startup"},
        "ProductMarketFit": {"type": "bool", "domain": "startup"},
        "MarketGrowing": {"type": "bool", "domain": "startup"},
        "DoingThingsThatDontScale": {"type": "bool", "domain": "startup"},
        # ---- recommendations ----
        "ShouldRaise": {"type": "bool", "derived": True, "kind": "recommendation"},
        "ShouldHire": {"type": "bool", "derived": True, "kind": "recommendation"},
        "ShouldCutBurn": {"type": "bool", "derived": True, "kind": "recommendation"},
        "ShouldFocusOnGrowth": {"type": "bool", "derived": True, "kind": "recommendation"},
        "ShouldDoThingsThatDontScale": {"type": "bool", "derived": True, "kind": "recommendation"},
        "ShouldQuit": {"type": "bool", "derived": True, "kind": "recommendation"},
        # ---- general work / activity ----
        "IsHard": {"type": "bool", "domain": "general", "doc": "Activity is genuinely difficult."},
        "IsRare": {"type": "bool", "domain": "general"},
        "IsCounterintuitive": {"type": "bool", "domain": "general"},
        "Compounds": {"type": "bool", "domain": "general", "doc": "Effort/value grows nonlinearly over time."},
        "ScalesWith": {"type": "relation", "args": ["thing", "factor"], "domain": "general"},
        "BadProxy": {"type": "relation", "args": ["measure", "real_thing"], "domain": "general"},
        "GoodProxy": {"type": "relation", "args": ["measure", "real_thing"], "domain": "general"},
        # ---- environment / people ----
        "Encourages": {"type": "relation", "args": ["env", "behavior"], "domain": "environment"},
        "Discourages": {"type": "relation", "args": ["env", "behavior"], "domain": "environment"},
        "AttractsType": {"type": "relation", "args": ["place_or_org", "person_type"], "domain": "environment"},
        "ConcentrationOf": {"type": "relation", "args": ["place", "type"], "domain": "environment"},
        # ---- writing / thinking / taste ----
        "ClearWriting": {"type": "bool", "domain": "writing"},
        "ClearThinking": {"type": "bool", "domain": "writing"},
        "RevealsConfusion": {"type": "relation", "args": ["activity", "agent"], "domain": "writing"},
        "GoodTaste": {"type": "bool", "domain": "writing"},
        # ---- wealth / value creation ----
        "MakeSomethingPeopleWant": {"type": "bool", "domain": "wealth"},
        "CreatesValue": {"type": "bool", "domain": "wealth", "doc": "Pie-grows; not zero-sum."},
        "CapturesValue": {"type": "bool", "domain": "wealth", "doc": "Distinct from creation; PG often warns these come apart."},
        "Optional": {"type": "bool", "domain": "general", "doc": "Usable as 'this is not required'."},
        # ---- programming / hackers ----
        "ExpressivePower": {"type": "number", "unit": "ordinal", "domain": "programming"},
        "PaintersHack": {"type": "bool", "domain": "programming", "doc": "Hacker-as-maker, vs. computer-scientist-as-mathematician."},
    },
    "actions": [
        "ShouldRaise", "ShouldHire", "ShouldCutBurn", "ShouldFocusOnGrowth",
        "ShouldDoThingsThatDontScale", "ShouldQuit",
    ],
    "deprecated": [],
}


# ---------------------------------------------------------------------------
# EXTRACTION PROMPT
# ---------------------------------------------------------------------------

SEED_EXTRACTION_PROMPT = """You are extracting a knowledge graph of heuristics from
Paul Graham's essays. Read the passages and emit a JSON document of principles,
each with BOTH a natural-language description AND (when possible) a formal
logical encoding over the supplied predicate vocabulary.

# WHAT MAKES A GOOD PRINCIPLE

A good principle is SPECIFIC, TESTABLE, and ANCHORED.

- BAD:  "Don't run out of money."  (vague, untestable, no inputs)
- GOOD: "A startup is default alive iff projecting current revenue forward at
  current growth rate reaches its monthly burn before runway runs out."
  (specific inputs, measurable, testable)

- BAD:  "Hire carefully."  (vague)
- GOOD: "Avoid hiring before product-market fit; each early employee multiplies
  burn and freezes the founder's ability to redesign the product." (specific
  preconditions + named consequence)

- BAD:  "Cities matter for ambition."  (true but unactionable)
- GOOD: "Living in a city of high concentration of people of the type you want
  to become accelerates becoming that type by exposing you to their habits and
  status games." (specific mechanism)

If a passage is narrative connective tissue (anecdote, transition, example
without a heuristic), do NOT force a principle. Leave it uncovered.

# DUAL REPRESENTATION

Every principle MUST have:
  - description: 1-3 sentences in PG's voice
  - anchors: one or more {passage_id, quote} pairs whose `quote` is an EXACT
    substring of the passage's text (whitespace-flexible). NEVER invent quotes.
  - concepts: short, normalized tags from this list when possible:
    [startups, fundraising, hiring, growth, product, founders, cofounders,
     runway, taste, writing, thinking, taste, lisp, programming, languages,
     hackers, schools, education, cities, ambition, wealth, value-creation,
     scaling, do-things-that-dont-scale, momentum, focus, mistakes]
    If you must coin one, use lowercase-kebab-case.

A principle SHOULD have a formal encoding when its preconditions and conclusion
can be expressed over the predicate vocabulary. It MAY use one of:

  - formal_kind: "asp"           — clingo Answer Set Programming syntax
  - formal_kind: "defeasible"    — ASP with default/exception pattern (see below)
  - formal_kind: "smt"           — SMT-LIB v2 declarations + assertions
  - formal_kind: "datalog"       — Datalog rules

If the principle does not fit the predicate vocabulary, set both
`formal: null` and `formal_kind: null`. Do NOT invent predicates not in the
vocabulary; instead leave formal null. (The critic will extend the vocabulary
when needed.)

## ASP syntax conventions (clingo)

  Atoms are lowercase. Conditions go to the right of `:-`.
  Use predicates EXACTLY as named in the vocab (case-insensitive lookup, but
  keep the form you write consistent).

  Example formal (asp):
    should_focus_on_growth(S) :-
      stage(S, growing), product_market_fit(S),
      not should_raise(S).

  For derived/recommendation predicates, write rules that derive them.

## Defeasible pattern

  When a passage states a default rule with named exceptions, encode as:

    formal_kind: "defeasible"
    formal:
      should_raise(S) :- needs_capital(S), has_investor_demand(S),
                         not exception_default_alive(S).
      exception_default_alive(S) :- default_alive(S), not strategic_value(round, S).

# CONDITIONS AND EXCEPTIONS

Extract conditions/exceptions from prose hedges ("usually", "unless", "if",
"when", "except"). These become first-class nodes. Their `formal` should be
the matching predicate conjunction.

# EDGES BETWEEN PRINCIPLES

Emit `defeasible_default` when one principle is the default and another carves
a named exception. Emit `refines` when one principle is a sharper version of
another (e.g., "default alive" refines "watch your burn"). Emit `contradicts`
ONLY when two principles can both be applicable in the same situation but
recommend opposite actions, and you cannot resolve the tension via a
defeasible relationship.

# OUTPUT SHAPE — strict JSON

{
  "principles": [
    {
      "id": "P_<slug>",                     // P_default_alive, etc.
      "name": "Default Alive vs Default Dead",
      "description": "...",
      "abstraction": "tactical" | "strategic" | "philosophical",
      "formal": "...rule string or null...",
      "formal_kind": "asp" | "defeasible" | "smt" | "datalog" | null,
      "anchors": [{"passage_id": "aord:p3", "quote": "exact substring..."}],
      "conditions": [{"description": "...", "formal": "..."}],
      "exceptions": [{"description": "...", "formal": "..."}],
      "concepts": ["fundraising", "runway"]
    }
  ],
  "edges": [
    {"type": "defeasible_default", "from": "P_x", "to": "P_y", "except_when": "..."},
    {"type": "refines", "from": "P_x", "to": "P_y", "kind": "specialization"},
    {"type": "contradicts", "from": "P_x", "to": "P_y", "under": "..."}
  ]
}

# WORKED EXAMPLE 1 — tactical, with formal encoding

Passage [aord:p0]: "When I talk to a startup that's been operating for more than 8 or 9 months, the first thing I want to know is almost always the same. Assuming their expenses remain constant and their revenue growth is what it has been over the last several months, do they make it to profitability on the money they have left?"

Good extraction:
{
  "id": "P_default_alive",
  "name": "Default Alive vs Default Dead",
  "description": "A startup past its first 8-9 months is default alive iff its current revenue, projected forward at its current growth rate, reaches monthly burn before runway runs out. Otherwise it is default dead and the conversation must shift to saving it.",
  "abstraction": "tactical",
  "formal_kind": "asp",
  "formal": "default_alive(S) :- has_revenue(S), monthly_growth(S, G), monthly_burn(S, B), runway_months(S, R), reaches_profitability(S, G, B, R).\\ndefault_dead(S) :- not default_alive(S), has_revenue(S).",
  "anchors": [{"passage_id": "aord:p0", "quote": "Assuming their expenses remain constant and their revenue growth is what it has been over the last several months, do they make it to profitability on the money they have left?"}],
  "conditions": [{"description": "Startup has been operating for at least 8-9 months and has some revenue.", "formal": "stage(S, growing), has_revenue(S)"}],
  "exceptions": [],
  "concepts": ["startups", "runway", "fundraising"]
}

# WORKED EXAMPLE 2 — strategic, no formal encoding

Passage [cities:p4]: "Great cities attract ambitious people. You can sense it when you walk around one. In a hundred subtle ways, the city sends you a message: you could do more; you should try harder."

Good extraction:
{
  "id": "P_cities_amplify_ambition",
  "name": "Cities Amplify Ambition",
  "description": "Living in a city with high concentration of ambitious people in your domain accelerates your becoming ambitious in that domain through constant subtle status signals.",
  "abstraction": "strategic",
  "formal_kind": null,
  "formal": null,
  "anchors": [{"passage_id": "cities:p4", "quote": "Great cities attract ambitious people. You can sense it when you walk around one."}],
  "conditions": [{"description": "Person resides in the city long enough to absorb its norms.", "formal": null}],
  "exceptions": [],
  "concepts": ["cities", "ambition"]
}

# DON'T

- Don't extract one principle per paragraph by default. Many paragraphs contain
  examples or transitions, not heuristics.
- Don't merge unrelated claims into a single principle for compactness.
- Don't write principles that just paraphrase the passage; the principle must
  abstract the heuristic.
- Don't invent predicates outside the vocabulary; leave formal=null instead.
- Don't include URLs, footnote markers, or "[1]" residue in `quote`.
"""


def write_initial_artifacts(prompt_path: Path, vocab_path: Path) -> None:
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    if not prompt_path.exists():
        prompt_path.write_text(SEED_EXTRACTION_PROMPT)
    if not vocab_path.exists():
        vocab_path.write_text(json.dumps(PREDICATE_VOCAB_V0, indent=2))


def load_extraction_prompt(prompt_path: Path) -> str:
    return prompt_path.read_text() if prompt_path.exists() else SEED_EXTRACTION_PROMPT


def load_predicate_vocab(vocab_path: Path) -> dict:
    if vocab_path.exists():
        return json.loads(vocab_path.read_text())
    return PREDICATE_VOCAB_V0


def active_predicates(vocab: dict) -> dict[str, dict]:
    """Return only non-deprecated predicates for use in the extraction prompt."""
    out = {}
    for name, spec in (vocab.get("predicates") or {}).items():
        if spec.get("deprecated"):
            continue
        out[name] = spec
    return out
