"""
LangGraph workflow for Corrective RAG.

This module defines the graph (workflow) that connects all the nodes together.
LangGraph lets us build a stateful, multi-step pipeline with conditional routing.

The flow:
  START -> retrieve -> grade_documents -> [conditional check]
                                            |
                          +-----------------+-----------------+
                          |                                   |
                   (docs relevant)                    (docs NOT relevant)
                          |                                   |
                       generate                        transform_query
                          |                                   |
                         END                           web_search_node
                                                              |
                                                           generate
                                                              |
                                                             END
"""

from langgraph.graph import StateGraph, START, END

from state import GraphState
from nodes import (
    retrieve,
    grade_documents,
    transform_query,
    web_search_node,
    generate,
    decide_to_generate,
)


def build_graph():
    """
    Build and compile the Corrective RAG graph.

    Returns:
        A compiled LangGraph that can be invoked with a question.
    """
    # Create a new graph with our state schema
    workflow = StateGraph(GraphState)

    # --- Add nodes ---
    # Each node is a function that takes the state and returns state updates.
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("transform_query", transform_query)
    workflow.add_node("web_search_node", web_search_node)
    workflow.add_node("generate", generate)

    # --- Add edges ---

    # Step 1: Start by retrieving documents
    workflow.add_edge(START, "retrieve")

    # Step 2: After retrieval, grade the documents for relevance
    workflow.add_edge("retrieve", "grade_documents")

    # Step 3: Conditional routing - decide whether to web search or generate
    # The decide_to_generate function returns either "web_search" or "generate"
    workflow.add_conditional_edges(
        "grade_documents",          # After grading...
        decide_to_generate,         # ...call this routing function...
        {
            "web_search": "transform_query",   # ...if "web_search" -> rewrite query
            "generate": "generate",            # ...if "generate"   -> go straight to answer
        },
    )

    # Step 4a: After rewriting the query, do a web search
    workflow.add_edge("transform_query", "web_search_node")

    # Step 4b: After web search, generate the answer
    workflow.add_edge("web_search_node", "generate")

    # Step 5: After generating, we're done
    workflow.add_edge("generate", END)

    # Compile the graph into an executable
    app = workflow.compile()
    return app
