"""
LangGraph definition for Adaptive RAG.

This file wires all the nodes together into a StateGraph -- a directed graph
where each node is a function and edges define the flow between them.

Adaptive RAG is the most advanced graph in this guide.  It combines:
    - ROUTING   (from Adaptive RAG theory) to pick the best strategy
    - GRADING   (from Corrective RAG) to filter bad documents
    - SELF-CHECK (from Self RAG) to catch hallucinations and bad answers
    - WEB SEARCH (from Web Search RAG) as a fallback data source

Flow overview:
    START
      |
    route_query  (LLM classifies the question)
      |
      +--[vectorstore]--> retrieve --> grade_documents
      |                                   |
      |                     [relevant]--> generate --> grade_hallucination
      |                     [not]-------> web_search_node --> generate ...
      |
      +--[web_search]----> web_search_node --> generate --> grade_hallucination
      |
      +--[direct]--------> direct_answer --> END
      |
    After generate:
      grade_hallucination --> grade_answer --> decide_after_generation
        |                                        |
        [end] --> END                         [retry] --> transform_query --> web_search_node --> generate ...
"""

from langgraph.graph import StateGraph, END

from state import GraphState
from nodes import (
    route_query,
    retrieve,
    web_search_node,
    grade_documents,
    generate,
    transform_query,
    grade_hallucination,
    grade_answer,
    direct_answer,
    route_datasource,
    route_after_grading,
    decide_after_generation,
)


def build_graph():
    """
    Build and compile the Adaptive RAG graph.

    Returns:
        A compiled LangGraph that can be invoked with:
            graph.invoke({"question": "...", "retry_count": 0, ...})
    """

    # --- Step 1: Create the graph with our state schema ---
    workflow = StateGraph(GraphState)

    # --- Step 2: Add all nodes ---
    # Each string is the node name; the second arg is the function to call.
    workflow.add_node("route_query", route_query)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("web_search_node", web_search_node)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("transform_query", transform_query)
    workflow.add_node("grade_hallucination", grade_hallucination)
    workflow.add_node("grade_answer", grade_answer)
    workflow.add_node("direct_answer", direct_answer)

    # --- Step 3: Set the entry point ---
    workflow.set_entry_point("route_query")

    # --- Step 4: Add edges ---

    # After route_query, use the datasource field to pick the next node
    workflow.add_conditional_edges(
        "route_query",
        route_datasource,
        {
            "vectorstore": "retrieve",
            "web_search": "web_search_node",
            "direct": "direct_answer",
        },
    )

    # Vectorstore path: retrieve --> grade --> conditional
    workflow.add_edge("retrieve", "grade_documents")

    workflow.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate": "generate",
            "web_search": "web_search_node",
        },
    )

    # Web search path (both direct web_search route and fallback from grading)
    # feeds into generate
    workflow.add_edge("web_search_node", "generate")

    # After generation, check quality (Self-RAG pattern)
    workflow.add_edge("generate", "grade_hallucination")
    workflow.add_edge("grade_hallucination", "grade_answer")

    # After grading the answer, decide: done or retry?
    workflow.add_conditional_edges(
        "grade_answer",
        decide_after_generation,
        {
            "end": END,
            "retry": "transform_query",
        },
    )

    # Retry loop: rewrite query --> web search --> generate (loops back)
    workflow.add_edge("transform_query", "web_search_node")

    # Direct answer path goes straight to END
    workflow.add_edge("direct_answer", END)

    # --- Step 5: Compile and return ---
    return workflow.compile()
