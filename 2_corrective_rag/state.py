"""
State definition for Corrective RAG.

The state is a dictionary that flows through every node in the graph.
Each node reads from the state, does its work, and returns updates to the state.
Think of it as the "shared memory" that all steps can read and write to.
"""

from typing import TypedDict


class GraphState(TypedDict):
    """
    Represents the state of the Corrective RAG graph.

    Attributes:
        question: The user's original (or rewritten) question.
        generation: The final generated answer from the LLM.
        documents: List of retrieved document contents (as strings).
        web_search_needed: "yes" or "no" - whether we need to fall back to web search.
    """
    question: str
    generation: str
    documents: list[str]
    web_search_needed: str  # "yes" or "no"
