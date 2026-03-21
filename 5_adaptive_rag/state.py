"""
State definition for Adaptive RAG.

Adaptive RAG is the "master" method that combines routing + Corrective RAG +
Self-RAG into a single intelligent pipeline. The state carries everything the
graph needs to decide WHICH strategy to use and HOW to evaluate the result.

The state is a dictionary that flows through every node in the graph.
Each node reads from the state, does its work, and returns updates to the state.
Think of it as the "shared memory" that all steps can read and write to.

New compared to earlier methods:
    - datasource: tells us which route the query was sent to
    - retry_count: tracks how many times we have retried (to prevent infinite loops)
"""

from typing import TypedDict


class GraphState(TypedDict):
    """
    Represents the state of the Adaptive RAG graph.

    Attributes:
        question: The user's original (or rewritten) question.
        generation: The final generated answer from the LLM.
        documents: List of retrieved document contents (as strings).
        datasource: Which strategy was chosen - "vectorstore", "web_search", or "direct".
        web_search_needed: "yes" or "no" - whether we need to fall back to web search.
        retry_count: How many times we have retried generation (prevents infinite loops).
    """

    question: str
    generation: str
    documents: list[str]
    datasource: str  # "vectorstore", "web_search", or "direct"
    web_search_needed: str  # "yes" or "no"
    retry_count: int
