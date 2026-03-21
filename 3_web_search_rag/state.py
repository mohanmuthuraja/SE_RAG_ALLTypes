"""
State definition for Web Search RAG.

In LangGraph, "state" is a dictionary that flows through the graph.
Each node reads from and writes to this shared state.
Think of it as a clipboard that gets passed from one worker to the next.
"""

from typing import TypedDict


class GraphState(TypedDict):
    """
    The state that flows through our Web Search RAG graph.

    Attributes:
        question: The user's original question.
        generation: The final LLM-generated answer.
        search_results: Documents retrieved from web search.
        documents: Combined results from all sources (web + vector store),
                   deduplicated and ready for the LLM.
    """
    question: str
    generation: str
    search_results: list[str]
    documents: list[str]  # combined results from web search + vector store
