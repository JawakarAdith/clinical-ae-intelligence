# src/rag/state.py

from typing import List, Dict, Sequence
from typing_extensions import TypedDict, Annotated
import operator


def merge_lists(a: list, b: list) -> list:
    """Merges two lists — used for parallel node outputs."""
    return a + b


def keep_last(a: str, b: str) -> str:
    """Keeps last non-empty string — used for parallel node outputs."""
    return b if b else a


class AgentState(TypedDict):
    """
    Shared state flowing through all graph nodes.
    Annotated keys handle parallel node writes safely.
    """
    query: str
    route: str
    collections_to_search: List[str]
    run_analytics: bool

    # Annotated — safe for parallel writes
    # merge_lists combines results from both nodes
    retrieved_chunks: Annotated[List[Dict], merge_lists]
    analytics_result: Annotated[str, keep_last]

    context: str
    answer: str
    tokens_used: int
    model: str
    status: str
    error: str