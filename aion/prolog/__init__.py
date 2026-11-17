"""Prolog integration: a persistent SWI subprocess speaking JSONL over stdio."""

from .server import (
    PrologError, PrologInjection, PrologServer, PrologTimeout, QueryResult,
    RUNTIME, split_sentences,
)

__all__ = [
    "PrologServer", "QueryResult", "PrologError", "PrologInjection",
    "PrologTimeout", "RUNTIME", "split_sentences",
]
