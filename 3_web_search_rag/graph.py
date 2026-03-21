"""
LangGraph workflow for Web Search RAG.

This module wires the nodes together into a linear graph:

    START --> web_search_node --> retrieve_from_vectorstore --> combine_sources --> generate --> END

LangGraph is a framework that lets us define workflows as graphs.
Each node is a function, and edges define the execution order.
"""

from langgraph.graph import StateGraph, START, END
from .state import GraphState
from .nodes import (
    web_search_node,
    retrieve_from_vectorstore,
    combine_sources,
    generate,
)


def build_graph():
    """
    Build and compile the Web Search RAG graph.

    The graph follows a simple linear flow:
      1. Search the web for relevant information
      2. Also retrieve from local vector store
      3. Combine and deduplicate both sources
      4. Generate an answer from the combined context

    Returns:
        A compiled LangGraph that can be invoked with {"question": "..."}.
    """
    # Create a new graph with our state schema
    workflow = StateGraph(GraphState)

    # --- Add nodes ---
    # Each node is registered with a name and a function
    workflow.add_node("web_search_node", web_search_node)
    workflow.add_node("retrieve_from_vectorstore", retrieve_from_vectorstore)
    workflow.add_node("combine_sources", combine_sources)
    workflow.add_node("generate", generate)

    # --- Add edges (define the execution order) ---
    # START -> web search -> vector store retrieval -> combine -> generate -> END
    workflow.add_edge(START, "web_search_node")
    workflow.add_edge("web_search_node", "retrieve_from_vectorstore")
    workflow.add_edge("retrieve_from_vectorstore", "combine_sources")
    workflow.add_edge("combine_sources", "generate")
    workflow.add_edge("generate", END)

    # Compile the graph so it can be executed
    compiled_graph = workflow.compile()
    return compiled_graph
