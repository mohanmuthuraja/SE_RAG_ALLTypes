"""
Corrective RAG - Main Entry Point.

Run this file to try Corrective RAG interactively or with a single question.

Corrective RAG (CRAG) improves on simple RAG by checking whether retrieved
documents are actually relevant. If they aren't, it rewrites the query and
falls back to web search to find better information.

Usage:
    python main.py                          # Interactive mode
    python main.py "What is machine learning?"  # Single question
"""

import sys
import os

# Add project root to path so we can import shared modules and local modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from graph import build_graph


def run_query(question: str) -> dict:
    """
    Run a single question through the Corrective RAG pipeline.

    This builds the graph, runs the question through all the steps
    (retrieve, grade, optionally web search, generate), and returns
    the final state.

    Args:
        question: The user's question.

    Returns:
        The final graph state dict containing the answer in "generation".
    """
    # Build the LangGraph workflow
    app = build_graph()

    # Run the graph with the initial state
    # Only the question is required; other fields will be filled by the nodes
    result = app.invoke({"question": question})

    return result


def main():
    """Main entry point - handles CLI args or starts interactive mode."""

    # If a question was passed as a command-line argument, answer it and exit
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(f"\nQuestion: {question}\n")
        result = run_query(question)
        print(f"\nAnswer: {result['generation']}\n")
        return

    # Otherwise, start an interactive loop
    print("=" * 60)
    print("  Corrective RAG (CRAG) - Interactive Mode")
    print("=" * 60)
    print("Ask questions and CRAG will retrieve, verify, and answer.")
    print("If retrieved docs aren't relevant, it falls back to web search.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            question = input("Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        print()
        result = run_query(question)
        print(f"\nAnswer: {result['generation']}\n")
        print("-" * 60)


if __name__ == "__main__":
    main()
