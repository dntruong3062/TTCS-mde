"""LangBiTe Python Testing Engine.

Reads a ``langbite-spec`` v1 JSON file (generated from a ``.lb`` model by the Langium tool of Phase 1),
generates prompt instances, queries the LLMs under test, evaluates the answers with rule-based oracles
and an optional LLM judge, and writes traceable JSON and Markdown reports.
"""

__version__ = "0.1.0"
