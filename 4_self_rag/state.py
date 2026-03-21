"""
State definition for Self RAG.

Self RAG adds a critical field compared to simpler methods: retry_count.
The state flows through the graph, and each node reads/updates it.
Think of it as the "shared memory" that all steps can read and write to.

Key addition: retry_count
    Self RAG can LOOP - if the answer has hallucinations or doesn't address
    the question, it rewrites the query and tries again. But we need a safety
    net to prevent infinite loops. retry_count tracks how many times we've
    retried, and we stop after MAX_RETRIES (3) attempts.
"""

from typing import TypedDict


class GraphState(TypedDict):
    """
    Represents the state of the Self RAG graph.

    Attributes:
        question:    The user's original (or rewritten) question.
        generation:  The LLM-generated answer.
        documents:   List of retrieved document contents (as strings).
        retry_count: How many times we've retried so far.
                     Starts at 0, incremented each time we rewrite the query.
                     When retry_count >= MAX_RETRIES (3), we stop looping
                     and return whatever answer we have, even if imperfect.
                     This is our safety net against infinite loops!
    """
    question: str
    generation: str
    documents: list[str]
    retry_count: int  # Safety net: prevents infinite loops, max 3
