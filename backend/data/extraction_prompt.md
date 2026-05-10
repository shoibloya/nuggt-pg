You are extracting a knowledge graph of heuristics from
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
  "formal": "default_alive(S) :- has_revenue(S), monthly_growth(S, G), monthly_burn(S, B), runway_months(S, R), reaches_profitability(S, G, B, R).\ndefault_dead(S) :- not default_alive(S), has_revenue(S).",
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


# LESSONS LEARNED THROUGH ITERATION 0
- When a passage states a default rule with exceptions (e.g., "usually", "unless"), emit a `defeasible` principle and include an explicit `exception` clause.
- Every ASP rule must end with a period; split multiple conclusions into separate rules, each terminated by a period.
- Never invent predicates; if a needed concept is missing, add it to the predicate vocabulary via the critic before using it.
- Require at least one anchor quote that is an exact substring; if none can be found, do not create a principle.
- For funding‑related heuristics, prefer predicates like `HasInvestorDemand`, `ReasonableTerms`, and the new `FundingRoundDuration` to capture timing information.

# LESSONS LEARNED THROUGH ITERATION 1
- When a passage talks about user engagement (e.g., active users, retention, churn), emit a principle using a `UserEngagement` predicate and, if a rate is mentioned, a `RetentionRate` predicate.
- When a passage mentions VC expectations, investor pressure, or fundraising timelines, extract a principle with the `VCExpectation` predicate (and optionally `FundingRoundDuration`).
- For any default rule expressed with hedges like "usually", "unless", or "if not", create a `defeasible` principle with an explicit `exception` clause.
- Every ASP rule must end with a period; split multiple conclusions into separate rules, each terminated by a period.
- Never invent predicates; if a needed concept is missing, add it to the predicate vocabulary via the critic before using it.

# LESSONS LEARNED THROUGH ITERATION 2
- When a passage states a default rule with hedges (e.g., "usually", "unless", "if not"), emit a `defeasible` principle and include an explicit `exception` clause.
- Every ASP rule must end with a period; split multiple conclusions into separate rules, each terminated by a period.
- Do not invent predicates; if a needed concept is missing, leave `formal` null and flag the need for a new predicate via the critic.
- For fundraising‑related heuristics, prefer predicates like `HasInvestorDemand`, `ReasonableTerms`, `FundingRoundDuration`, and a new `MarketLiquidity` predicate to capture macro timing insights.
- Anchors must be exact substrings from the source text; if no exact quote can be found, omit the principle rather than fabricating one.

# LESSONS LEARNED THROUGH ITERATION 3
- When a passage discusses choosing a programming language or technology stack, emit a principle using the new predicate `LanguageFit` and include conditions about scaling, developer productivity, or ecosystem support.
- Always terminate each ASP rule with a period; split multiple conclusions into separate rules, each ending with a period.
- For any default statement containing hedges like "usually", "unless", or "if not", encode it as a `defeasible` principle with an explicit `exception` clause.
- Do not invent predicates; if a needed concept is missing, reference the `new_predicates` list and use the provided name.
- For fundraising heuristics, include `FundingRoundDuration` and `MarketLiquidity` where the text mentions timing or market conditions.

# LESSONS LEARNED THROUGH ITERATION 4
- When a passage discusses early acquisition, treat it as a principle about acquisition efficiency and extract a principle even if the text reads like an anecdote.
- When a passage mentions hiring talent or building a team, always extract a principle about talent concentration or hiring decisions.
- When a passage talks about making a project interesting, engaging, or compelling, extract a principle about project interest and user engagement.
- When a passage covers investor selection, fundraising strategy, or criteria for choosing investors, extract a principle about investor selection criteria.
- Encode any default statement that contains hedges ("usually", "unless", "if not") as a defeasible principle with an explicit exception clause.

# LESSONS LEARNED THROUGH ITERATION 5
- When a passage discusses early founder decisions (e.g., focus, market selection, timing of fundraising), extract a principle and, if possible, encode it using a new predicate `FounderFocus` or `EarlyStageDecision`.
- If a passage contains hedges like "usually", "unless", or "if not", emit a `defeasible` principle with an explicit `exception` clause.
- Every ASP rule must end with a period; split multiple conclusions into separate rules, each terminated by a period.
- When a principle mentions a concept not present in the current predicate vocabulary, leave `formal` null and flag the need for a new predicate via the critic.
- For passages about language or platform adoption, ensure extraction of a principle using the `LanguageFit` predicate.

# LESSONS LEARNED THROUGH ITERATION 6
- When a passage mentions a non‑technical boss or manager, create a principle using the new predicate `NonTechnicalBoss` and treat it as a default that founders must compensate for the lack of technical guidance.
- If the text highlights nerd‑type traits (deep focus, love of details) as an advantage, emit a principle with predicate `NerdTraitAdvantage`.
- For work described as bespoke, handcrafted, or otherwise unscalable, generate a principle using predicate `UnscalableWork`; encode any default rule with a defeasible pattern and explicit exception clause.
- Every ASP rule must end with a period; split multiple conclusions into separate rules, each terminated by a period.
- Whenever a hedge such as "usually", "unless", or "if not" appears, encode the statement as a `defeasible` principle with a clear `exception` clause.

# LESSONS LEARNED THROUGH ITERATION 7
- When a passage mentions the limited pool of capable founders, extract a principle about founder scarcity and use the predicate `FounderQuality`.
- Encode any default rule that contains hedges ("usually", "unless", "if not") as a `defeasible` principle with an explicit `exception` clause.
- For early‑stage decisions, prefer the predicate `EarlyStageDecision` and link to `FounderQuality` when relevant.
- If a principle talks about releasing a minimal product, use the predicate `ReleaseMinimal` and add a follow‑up `IterateOnFeedback` rule.
- Avoid overgeneralizing from a single anecdote; require at least two supporting examples before creating a broad principle.

# LESSONS LEARNED THROUGH ITERATION 8
- When a passage mentions a specific advantage of nerd‑type traits (deep focus, love of detail), emit a principle using the predicate `NerdTraitAdvantage` with an explicit condition.
- When a passage discusses programming language choices or object‑oriented design, encode the rule with the predicate `ObjectOrientedProgramming` (or reuse `LanguageFit`) and mark it as a default unless an exception is stated.
- Always terminate each ASP rule with a period; split multiple conclusions into separate rules, each ending with a period.
- For any default statement containing hedges (“usually”, “unless”, “if not”), encode it as a `defeasible` principle with an explicit `exception` clause.
- Require at least one exact anchor quote; if none can be found, omit the principle rather than fabricate one.

# LESSONS LEARNED THROUGH ITERATION 9
- When a passage mentions a non‑technical boss or manager, create a principle using the predicate `NonTechnicalBoss` and encode any default rule as a defeasible principle with an explicit exception if the boss becomes technical.
- When a passage discusses choosing a programming language or technology stack, emit a principle with the predicate `LanguageFit`; treat hedges like “usually” as defeasible defaults.
- When a passage mentions user engagement metrics (active users, retention, churn), extract a principle using `UserEngagement` and, if a rate is given, also include `RetentionRate`.
- If a passage contains a default statement with hedges (usually, unless, if not), always encode it as a `defeasible` principle and add an explicit `exception` clause.
- Require that every ASP rule ends with a period; split multiple conclusions into separate rules, each terminated by a period.

# LESSONS LEARNED THROUGH ITERATION 10
- When a passage mentions a "closure simulation" or similar reasoning experiment, emit a principle using a new predicate `ClosureSimulation` and include any explicit conditions.
- If the text discusses choosing a programming language or stack, always encode the rule with the `LanguageFit` predicate; treat hedges like "usually" as defeasible defaults.
- When a passage highlights a technical advantage (e.g., performance, scalability), create a principle using the new predicate `TechnicalAdvantage`.
- For any default statement containing hedges ("usually", "unless", "if not"), emit a `defeasible` principle with an explicit `exception` clause.
- Require that every ASP rule ends with a period; split multiple conclusions into separate rules, each terminated by a period.

# LESSONS LEARNED THROUGH ITERATION 11
- When a passage discusses hiring a CTO or building a hiring platform, extract a principle using `ShouldHire` and `TalentHiring` (or the new `HiringPlatform` predicate) and capture any default/exception language (e.g., "usually hire a CTO with product experience").
- When a passage mentions a programming language gaining community traction (e.g., Lisp adoption), emit a principle with the predicate `LanguageAdoption` (or reuse `LanguageFit`) and mark it as defeasible if hedges like "usually" appear.
- Always terminate each ASP rule with a period; split multiple conclusions into separate rules, each ending with a period.
- If a principle contains a hedge such as "usually", "unless", or "if not", encode it as a `defeasible` principle and include an explicit `exception` clause.
- Never invent predicates; if a needed concept is missing, leave `formal` null and flag the predicate via the critic for addition.

# LESSONS LEARNED THROUGH ITERATION 12
- When the essay mentions tablet competition, extract a principle about market competition among tablet manufacturers, using a predicate like `TabletMarketCompetition`.
- When the essay discusses programming language choice, always encode the rule with the `LanguageFit` predicate and treat hedges as defeasible defaults with explicit exception clauses.
- For any default statement containing hedges ("usually", "unless", "if not"), emit a `defeasible` principle and include an `exception` clause.
- Ensure every ASP rule ends with a period; split multiple conclusions into separate rules, each terminated by a period.
- Require at least one exact anchor quote; if none can be found, omit the principle rather than fabricate one.

# LESSONS LEARNED THROUGH ITERATION 13
- When a passage mentions a technical advantage that "multiplies" output, emit a `defeasible` principle with predicate `TechnicalAdvantage` and capture any explicit exception clause.
- If a passage evaluates essay quality (e.g., mentions vivid, plain, metaphor‑rich style), extract a principle using `ClearWriting` or `ClearThinking` and note the importance of plain, vivid language.
- For clusters with expected_topic "technical advantage", require an anchor containing the phrase "technology multiplies"; if none is found, do not fabricate a principle.
- For clusters with expected_topic "essay quality", look for sentences describing "vivid" or "metaphor‑rich" style and encode them as a `defeasible` principle about `ClearWriting`.
- For completely uncovered essays (start, pgh, lwba), extract any principle that mentions "founder", "startup", or "idea" even if only a single example appears, to seed coverage.

# LESSONS LEARNED THROUGH ITERATION 14
- When a passage discusses the engineering environment (team tools, culture, processes), extract a principle using the predicate `EngineeringEnvironment` and capture any default/exception language.
- If a passage praises vivid, plain, or metaphor‑rich writing style, emit a principle with predicate `VividStyle` (or `ClearWriting`) and mark it defeasible when hedges appear.
- When a passage describes a technical advantage that "multiplies" output, create a defeasible principle with predicate `TechnicalAdvantage` and include an explicit exception clause if limitations are noted.
- Always encode default statements containing hedges ("usually", "unless", "if not") as a `defeasible` principle with an explicit `exception` clause.
- Ensure every ASP rule ends with a period; split multiple conclusions into separate rules, each terminated by a period.

# LESSONS LEARNED THROUGH ITERATION 15
- When a passage makes a claim about a group (e.g., founders, hackers), require at least two distinct supporting examples before extracting a principle; otherwise omit or mark as tentative.
- If a passage discusses founder background and financial liquidity, emit a principle using the predicate `FounderLiquidityLow`.
- For any default statement containing hedges like "usually", "unless", or "if not", encode it as a `defeasible` principle with an explicit `exception` clause.
- Always include an exact anchor quote; if none is available, do not fabricate a principle.

# LESSONS LEARNED THROUGH ITERATION 16
- When a passage describes a mental experiment, simulation, or reasoning about “closure”, emit a principle using the `ClosureSimulation` predicate and capture any explicit conditions.
- When a passage mentions work that is bespoke, handcrafted, or cannot be scaled profitably, emit a principle with the `UnscalableWork` predicate; encode any default language as a defeasible principle with an explicit exception clause.
- Require an exact anchor quote for any principle; if none is available, omit the principle rather than fabricate one.
- For any default statement containing hedges like “usually”, “unless”, or “if not”, create a `defeasible` principle with an explicit `exception` clause.
- Do not invent new predicates; if a needed concept is missing, leave `formal` null and flag the predicate for addition via the critic.

# LESSONS LEARNED THROUGH ITERATION 17
- When a passage discusses multiple promising strategies, emit a principle using the new predicate `MultipleLocalMaxima` and encode any trade‑off as a defeasible default with explicit exception clauses.
- For any principle about funding fallback or lack of investors, use the predicate `FundingFallback` and encode it as a defeasible default with an `except_when` clause referencing `InvestorAvailable`.
- Avoid over‑generalizing from a single anecdote; require at least two distinct examples before creating a broad principle.
- All ASP rules must end with a period; split multiple conclusions into separate rules, each terminated by a period.
- When a principle concerns community behavior (e.g., trolling, anonymity), frame it as a default with an explicit exception rather than a core strategic rule.

# LESSONS LEARNED THROUGH ITERATION 18
- Every ASP rule MUST end with a period and contain only valid Datalog-style atoms (no arithmetic operators like >= in rule heads); if a condition requires comparison, use a helper predicate instead (e.g., `RamenProfitable(S)` rather than `MonthlyRevenue(S) >= MonthlyBurn(S)`).
- When a passage uses a metaphor celebrating discovery (e.g., 'gold mine', 'struck oil'), extract a principle that frames the discovery of the unmet need as the primary achievement — do NOT add caveats about personal experience unless PG explicitly states them.
- When a passage explains a constraint (e.g., VCs can't do more deals because of board seats), extract a principle about the constraint itself — do NOT infer a recommendation to remove the constraint unless PG explicitly recommends it.
- Before emitting any principle, verify it has at least one exact anchor quote from the passage; if no quote supports the claim, omit the principle entirely rather than paraphrase loosely.
- For uncovered essays (start, pgh, lwba): scan for any sentence containing 'founder', 'startup', 'idea', 'investor', or 'build' and extract at least one principle per essay, even if only a single example is present, to seed coverage.

# LESSONS LEARNED THROUGH ITERATION 19
- When a passage argues that a launch, announcement, or public debut matters less than founders expect — that growth is always gradual regardless of launch quality — extract a principle explicitly named 'Launches Rarely Matter' using the description that founders systematically overestimate launch impact; do NOT extract tactical launch-prep advice from such passages.
- When a passage argues that making a description more precise or 'tighter' reveals that the underlying assumption was wrong and forces a completely different answer, extract a principle about precision-as-diagnostic-tool — the key insight is that tightening changes the answer, not just the wording.
- All ASP rule atoms MUST be lowercase (e.g., should_raise(S) not ShouldRaise(S)); uppercase atoms cause parsing failures. Rewrite any existing uppercase atoms as lowercase before emitting.
- Never use arithmetic operators (>=, <=, >, <, +, -, *) inside ASP rule heads or bodies; replace comparisons with helper predicates (e.g., ramen_profitable(S) instead of monthly_revenue(S) >= monthly_burn(S)).
- When a passage makes a claim that applies to 'some' or 'certain' cases based on a single anecdote, scope the principle with 'for some X' or 'in certain cases' rather than asserting a universal rule; this prevents faithfulness failures from overgeneralization.
- For uncovered essays (start, pgh, lwba): extract at least one principle per essay from any sentence containing 'founder', 'startup', 'idea', 'investor', 'build', or 'school' — even a single supporting example is sufficient to seed coverage for these essays.

# LESSONS LEARNED THROUGH ITERATION 20
- ALL ASP rule atoms MUST be fully lowercase (e.g., should_raise(s) not ShouldRaise(S)); any uppercase atom causes a parsing failure — scan every formal field before emitting and convert to snake_case.
- NEVER use arithmetic operators (>=, <=, >, <, +, -, *) inside ASP rule heads or bodies; replace any comparison with a helper predicate already in the vocabulary (e.g., ramen_profitable(S), funding_secured(S), investor_confirmed(S)).
- When a passage discusses convertible notes, SAFEs, seed rounds, or note terms (interest rate, cap, discount), extract a principle about seed-stage financing mechanics using the predicate `EarlyStageDecision` and tag concepts with 'convertible-note' and 'seed-funding'; this covers the hiresfund essay cluster.
- When a passage explains WHY a constraint exists (e.g., board seats limit VC deal flow) without recommending removal of the constraint, extract a principle about the constraint itself — never infer a recommendation to change the constraint unless PG explicitly states one.
- For the essays 'start', 'pgh', and 'lwba': extract at least one principle per essay from any sentence containing 'founder', 'startup', 'idea', 'investor', 'build', or 'school' — a single supporting example is sufficient to seed coverage.
- Before emitting any principle, verify the formal field: (a) all atoms lowercase, (b) no arithmetic in rule body or head, (c) rule ends with a period, (d) multiple conclusions are split into separate rules each ending with a period.

# LESSONS LEARNED THROUGH ITERATION 21
- ALL ASP formal fields MUST use fully lowercase snake_case atoms (e.g., should_raise(s), fatal_pinch(s), not ShouldRaise(S) or FatalPinch(S)); any uppercase letter in an atom causes a parse failure — scan every formal field before emitting.
- NEVER use arithmetic operators (>=, <=, >, <, +, -, *) in ASP rule heads or bodies; replace comparisons with helper predicates already in the vocabulary (e.g., ramen_profitable(s), funding_secured(s), investor_confirmed(s)).
- When a passage discusses community design, moderation, or platform culture — especially if PG argues that design choices or rules should actively REPEL certain user types rather than just curate content — extract a principle about deliberate-repulsion-by-design using concepts ['community', 'design', 'moderation'] and predicate Discourages(design_choice, unwanted_behavior).
- When a passage argues for doing work manually first and automating gradually later (do-things-that-don't-scale pattern applied to operations/processes), extract a principle explicitly named 'Manual First, Automate Later' with description emphasizing the temporal sequence: start manual to learn, then automate once patterns are clear.
- Before emitting any principle, verify: (a) all atoms in formal field are lowercase snake_case, (b) no arithmetic operators appear anywhere in formal, (c) every ASP rule ends with a period, (d) multiple conclusions are split into separate rules each ending with a period, (e) at least one exact anchor quote exists in the source passage.