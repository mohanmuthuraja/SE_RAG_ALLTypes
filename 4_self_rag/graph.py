"""
Self RAG Graph - LangGraph StateGraph with a reflection loop.

This is the brain of Self RAG. It wires together all the nodes into a graph
with a REFLECTION LOOP - the key feature that makes Self RAG special.

The Flow (with reflection loop):
    START -> retrieve -> grade_documents -> generate -> grade_hallucination
                                                            |
                                            +---------------+---------------+
                                            |               |               |
                                        grounded      not_grounded     not_grounded
                                            |          (retries left)   (no retries)
                                            v               |               |
                                      grade_answer          |              END
                                            |               |
                                    +-------+-------+       |
                                    |               |       |
                                  useful        not_useful  |
                                    |          (retries?)   |
                                    v           |   |       |
                                   END          |   |       |
                                                |   v       |
                                                |  END      |
                                                |  (no      |
                                                | retries)  |
                                                v           v
                                          transform_query ---+
                                                |
                                                v
                                            retrieve (LOOP BACK!)

The loop is: transform_query -> retrieve -> grade_documents -> generate -> ...
This loop can repeat up to MAX_RETRIES (3) times before stopping.
"""

from langgraph.graph import StateGraph, END

from state import GraphState
from nodes import (
    retrieve,
    grade_documents,
    generate,
    grade_hallucination,
    grade_answer,
    transform_query,
    decide_after_hallucination,
    decide_after_grading,
)


def build_graph():
    """
    Build and compile the Self RAG graph with its reflection loop.

    The graph has 6 nodes and 2 conditional decision points:
        1. retrieve - fetch relevant documents
        2. grade_documents - filter out irrelevant documents
        3. generate - create an answer from the good documents
        4. grade_hallucination - is the answer grounded in the docs?
           -> DECISION: grounded? -> grade_answer
                        not grounded + retries left? -> transform_query (LOOP)
                        not grounded + no retries? -> END
        5. grade_answer - does the answer address the question?
           -> DECISION: useful? -> END
                        not useful + retries left? -> transform_query (LOOP)
                        not useful + no retries? -> END
        6. transform_query - rewrite the question and increment retry_count

    Returns:
        Compiled LangGraph that can be invoked with a state dict.
    """
    # Create the graph with our state schema
    workflow = StateGraph(GraphState)

    # --- Add all nodes ---
    # Each node is a function that takes state and returns state updates
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("grade_hallucination", grade_hallucination)
    workflow.add_node("grade_answer", grade_answer)
    workflow.add_node("transform_query", transform_query)

    # --- Define the edges (connections between nodes) ---

    # The graph starts at "retrieve"
    workflow.set_entry_point("retrieve")

    # Linear flow: retrieve -> grade_documents -> generate -> grade_hallucination
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_edge("grade_documents", "generate")
    workflow.add_edge("generate", "grade_hallucination")

    # CONDITIONAL: After hallucination check, decide what to do next
    # This is where the reflection loop begins!
    workflow.add_conditional_edges(
        "grade_hallucination",          # Source node
        decide_after_hallucination,     # Function that returns the route
        {
            # Map return values to destination nodes
            "grade_answer": "grade_answer",       # Grounded -> check answer quality
            "transform_query": "transform_query", # Not grounded -> rewrite & retry
            "end": END,                            # Not grounded, out of retries
        },
    )

    # CONDITIONAL: After answer quality check, decide what to do next
    workflow.add_conditional_edges(
        "grade_answer",             # Source node
        decide_after_grading,       # Function that returns the route
        {
            # Map return values to destination nodes
            "end": END,                            # Answer is useful, we're done!
            "transform_query": "transform_query", # Not useful -> rewrite & retry
        },
    )

    # THE LOOP: After rewriting the query, go back to retrieve
    # This creates the reflection loop: transform_query -> retrieve -> ... -> check -> transform_query -> ...
    workflow.add_edge("transform_query", "retrieve")

    # Compile the graph into a runnable
    graph = workflow.compile()
    print("Self RAG graph compiled successfully!")

    return graph
