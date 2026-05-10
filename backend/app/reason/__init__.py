"""paul-kg /reason — first-order-logic-style extraction and reasoning.

Strict isolation from the rest of the codebase:
  * Separate SQLite database (no Kuzu, no shared state).
  * Anthropic Sonnet only — no provider switching.
  * Mounted under `/api/reason/...`. The legacy iteration loop is untouched.

The module ships extraction first; reasoning lives on top of the same
graph and the same named inference rules later.
"""
