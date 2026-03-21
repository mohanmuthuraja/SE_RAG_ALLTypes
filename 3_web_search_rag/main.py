"""
Web Search RAG - Standalone Entry Point.

This script lets you run Web Search RAG directly from the command line.
It searches the web AND your local knowledge base, then combines both
sources to generate a well-informed answer.

Usage:
    python 3_web_search_rag/main.py
    python 3_web_search_rag/main.py "What is the latest in AI research?"
"""

import sys
import os

# ---------------------------------------------------------------------------
# Fix the Python path so we can import from the shared/ package.
# This adds the project root (parent of this folder) to sys.path.
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run_query(question: str) -> dict:
    """
    Run a question through the Web Search RAG pipeline.

    Args:
        question: The question to answer.

    Returns:
        The final graph state dict containing 'question', 'generation',
        'search_results', and 'documents'.
    """
    # Import here (after sys.path fix) so shared modules resolve correctly
    from graph import build_graph

    # Build the LangGraph workflow
    graph = build_graph()

    # Run the graph with the user's question
    result = graph.invoke({"question": question})
    return result


def main():
    """Parse arguments, run the query, and print results."""
    # Use the first command-line argument as the question, or a default
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = "What are the latest developments in artificial intelligence?"

    print("=" * 60)
    print("Web Search RAG")
    print("=" * 60)
    print(f"\nQuestion: {question}\n")

    # Run the full pipeline
    result = run_query(question)

    # Display the answer
    print("\n" + "=" * 60)
    print("ANSWER:")
    print("=" * 60)
    print(result.get("generation", "No answer generated."))

    # Show source counts for transparency
    search_count = len(result.get("search_results", []))
    doc_count = len(result.get("documents", []))
    print(f"\n(Sources: {search_count} web results, {doc_count} combined documents)")


if __name__ == "__main__":
    main()
