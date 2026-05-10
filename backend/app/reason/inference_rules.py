"""Named inference rules.

Stored as DATA, not code. The reasoner LLM must declare which rule it's
invoking at each derivation step; that declaration is what makes the
chain traceable. The extraction phase doesn't yet apply rules — but the
edge types proposed during extraction are exactly the relationships
these rules consume later.

Design choices:
  * Small, fixed set (10 rules). Easy for the LLM to hold in working
    memory, easy for the user to learn.
  * Each rule has a `natural` description (UI-facing) and a `formal`
    description (so the LLM has structure to anchor on).
  * The `when_to_use` field guides the LLM to pick the right rule
    instead of defaulting to "direct application" for everything.
  * Strength composition is a separate rule because it's the move that
    most often gets quietly skipped by LLMs — making it explicit forces
    the reasoner to acknowledge degraded confidence.
"""
from __future__ import annotations

from typing import TypedDict


class InferenceRule(TypedDict):
    id: str
    name: str
    natural: str
    formal: str
    when_to_use: str
    example: str


INFERENCE_RULES: list[InferenceRule] = [
    {
        "id": "R1",
        "name": "Direct application",
        "natural": (
            "If a rule says 'when A, then B' and the conversation tells me "
            "A is true, I conclude B."
        ),
        "formal": "Modus ponens: from (A → B) and A, derive B.",
        "when_to_use": (
            "Use whenever an axiom's antecedent is fully satisfied by the "
            "facts on the table — no exceptions firing, no overrides active."
        ),
        "example": (
            "Axiom A1: 'low runway → must raise now'. Founder says runway is "
            "4 months. → Conclude: must raise now."
        ),
    },
    {
        "id": "R2",
        "name": "Specialization",
        "natural": (
            "If two rules both apply but one is a more specific case of the "
            "other, prefer the specific one. The general rule is still true; "
            "the specific one is sharper."
        ),
        "formal": (
            "Given (A → C) and (A ∧ B → D) where (A ∧ B → D) REFINES (A → C), "
            "and both A and B hold, prefer D over C."
        ),
        "when_to_use": (
            "Use when a refining edge exists and the refinement's extra "
            "premise is satisfied. Avoids generic advice when sharper advice "
            "is available."
        ),
        "example": (
            "A1 says 'low runway → raise'. A5 refines A1 with 'low runway "
            "AND not shrinking → escapable pinch, raise calmly'. If revenue "
            "is growing, A5 fires and gives the sharper recommendation."
        ),
    },
    {
        "id": "R3",
        "name": "Override",
        "natural": (
            "Some rules say 'do X by default, but if Y holds, do Z instead'. "
            "If Y holds, the override fires and replaces the default."
        ),
        "formal": (
            "Given (A → B) and an OVERRIDES edge (C → ¬B when condition K), "
            "if A holds and K holds, conclude ¬B (the override wins)."
        ),
        "when_to_use": (
            "Use when an OVERRIDES edge points at a default conclusion and "
            "its condition is met. Without this, defeasible PG advice "
            "collapses into bad universal rules."
        ),
        "example": (
            "Default: 'always optimize for users'. Override: 'except when "
            "investors are about to close — then optimize for closing'. If "
            "the close is this week, the override wins."
        ),
    },
    {
        "id": "R4",
        "name": "Counterfactual branching",
        "natural": (
            "If a rule needs a fact I don't have, instead of asking right "
            "away I can imagine both possibilities and see if they lead to "
            "the same answer. If they do, no need to ask. If they diverge, "
            "ask the one question that would settle it."
        ),
        "formal": (
            "Given a goal G that requires P, and P is unknown: derive under "
            "P=true and under P=false. If both branches conclude G with "
            "compatible content, accept; if branches diverge, set P as the "
            "asking target."
        ),
        "when_to_use": (
            "Use whenever an axiom's antecedent can't be evaluated. Cheaper "
            "than asking; more honest than guessing."
        ),
        "example": (
            "If I don't know whether burn exceeds revenue, branch: (a) burn "
            "> revenue → fatal pinch, raise hard; (b) burn ≤ revenue → "
            "ramen-profitable, raise calmly. Diverges → ask."
        ),
    },
    {
        "id": "R5",
        "name": "Default assumption",
        "natural": (
            "When nothing in the conversation contradicts the typical case, "
            "I assume the typical case and mark the assumption."
        ),
        "formal": (
            "Given (A → B) with modality=default and no axiom whose "
            "antecedent is satisfied negates A, accept A as a working "
            "assumption with confidence reduced by one notch."
        ),
        "when_to_use": (
            "Use sparingly — only when neither branching nor asking adds "
            "decision-relevant information. Always surface the assumption "
            "in the answer so the user can reject it."
        ),
        "example": (
            "Founder didn't mention macro climate. Default: assume normal "
            "market. Mark: 'assuming this isn't a downturn'."
        ),
    },
    {
        "id": "R6",
        "name": "Contradiction surfacing",
        "natural": (
            "If two rules both apply and reach opposite conclusions, and no "
            "specialization or override resolves it, I name the tension "
            "explicitly and present both sides."
        ),
        "formal": (
            "Given derivations of B and ¬B and no R2/R3 resolution between "
            "them, mark CONTRADICTS(B, ¬B, unresolved) and present both in "
            "the answer."
        ),
        "when_to_use": (
            "Use when contradictions are real, not bugs. PG genuinely "
            "contradicts himself across essays — surface this honestly."
        ),
        "example": (
            "Essay A: 'fundraise from a position of strength'. Essay B: "
            "'take the bird in the hand'. Both apply. Neither overrides. "
            "Surface as a tension."
        ),
    },
    {
        "id": "R7",
        "name": "Compositional chaining",
        "natural": (
            "If A leads to B and B leads to C, then A leads to C. The chain "
            "is only as strong as its weakest link."
        ),
        "formal": (
            "Hypothetical syllogism: from (A → B) and (B → C), derive "
            "(A → C). Strength = min(strength(A→B), strength(B→C))."
        ),
        "when_to_use": (
            "Use when you need to bridge multiple axioms to reach a goal. "
            "Required for any non-trivial proof."
        ),
        "example": (
            "A3: growth ≥ 10%/mo → strong traction. A4: strong traction → "
            "fundraise easy. → Derived: growth ≥ 10%/mo → fundraise easy."
        ),
    },
    {
        "id": "R8",
        "name": "Predicate matching",
        "natural": (
            "If a rule is about 'a startup' and the conversation is about a "
            "specific startup, the rule applies to that startup. Same with "
            "founders, products, markets."
        ),
        "formal": (
            "Universal instantiation: from (∀x: P(x) → Q(x)) and the fact "
            "that the entity in conversation is an instance of x's type, "
            "derive P(this) → Q(this)."
        ),
        "when_to_use": (
            "Use to bridge between universal axioms (extracted from essays) "
            "and the specific case under discussion. Almost every proof "
            "starts here."
        ),
        "example": (
            "Axiom: 'all startups need to talk to users'. The conversation "
            "is about a startup. → Apply axiom to this startup."
        ),
    },
    {
        "id": "R9",
        "name": "Strength composition",
        "natural": (
            "If I combine a strong axiom with a weak one, the conclusion is "
            "weak. I have to acknowledge it, not pretend the chain stays "
            "strong."
        ),
        "formal": (
            "Conclusion strength = weakest input. Mapping: "
            "near-universal > strong > usual > sometimes > rare. Outputs at "
            "or below 'sometimes' must be flagged 'tentative' in the UI."
        ),
        "when_to_use": (
            "Use after every chain of two or more axioms. Without this, "
            "long chains feel deceptively confident."
        ),
        "example": (
            "Strong axiom + usual axiom → usual conclusion. Strong + rare → "
            "rare → flagged tentative."
        ),
    },
    {
        "id": "R10",
        "name": "Termination",
        "natural": (
            "Stop when I have all the propositions I need to answer the "
            "question. Don't keep deriving for fun."
        ),
        "formal": (
            "Halt the loop when goal G is in the derived set, or when the "
            "step budget is exhausted, or when no new derivations are "
            "possible."
        ),
        "when_to_use": (
            "Every loop must explicitly terminate with this rule. Prevents "
            "runaway exploration."
        ),
        "example": (
            "Goal: recommend(self, X). Once X is derived, stop. Don't keep "
            "exploring tangential axioms."
        ),
    },
]


# ---------------------------------------------------------------------------
# Edge types — the relationships extraction may propose between axioms.
# These are the substrate the inference rules consume; keeping them as
# data lets the UI render legends and the LLM hold a closed vocabulary.
# ---------------------------------------------------------------------------

class EdgeType(TypedDict):
    id: str
    name: str
    natural: str
    consumed_by_rule: str  # which inference rule uses it


EDGE_TYPES: list[EdgeType] = [
    {
        "id": "implies",
        "name": "implies",
        "natural": "A directly entails B.",
        "consumed_by_rule": "R1 (direct application) and R7 (chaining)",
    },
    {
        "id": "refines",
        "name": "refines",
        "natural": (
            "A is a more specific case of B. A says 'in this narrower "
            "situation, this sharper thing'."
        ),
        "consumed_by_rule": "R2 (specialization)",
    },
    {
        "id": "overrides",
        "name": "overrides",
        "natural": (
            "A replaces B's conclusion when a specific condition holds. "
            "B is the default; A is the exception."
        ),
        "consumed_by_rule": "R3 (override)",
    },
    {
        "id": "contradicts",
        "name": "contradicts",
        "natural": (
            "A and B reach opposite conclusions. May resolve via context, "
            "specificity, or recency — or remain a live tension."
        ),
        "consumed_by_rule": "R6 (contradiction surfacing)",
    },
    {
        "id": "supports",
        "name": "supports",
        "natural": (
            "A is evidence for B without being a strict implication. Used "
            "to attach passage-level observations to higher axioms."
        ),
        "consumed_by_rule": "R7 (chaining), with reduced strength",
    },
    {
        "id": "equivalent",
        "name": "equivalent",
        "natural": (
            "A and B express the same idea in different words. Useful for "
            "merging duplicates from different essays."
        ),
        "consumed_by_rule": "(structural — used by retrieval, not inference)",
    },
]

STRENGTH_ORDER = ["near-universal", "strong", "usual", "sometimes", "rare"]
MODALITIES = ["default", "strict", "contingent"]
SCOPES = ["universal", "generic", "specific"]
