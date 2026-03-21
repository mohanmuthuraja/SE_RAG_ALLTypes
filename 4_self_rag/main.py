"""
Self RAG - Standalone Entry Point

Self RAG generates an answer, then self-reflects by checking for hallucinations
and answer quality. If the checks fail, it rewrites the query and retries
(up to 3 times) to produce a better answer.

Usage:
    python main.py "What is machine learning?"
    python main.py                              # starts interactive mode
"""

import os
import sys

# Add the project root to Python's path so we can import from 'shared'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph import build_graph


def run_query(question: str, graph=None):
    """
    Run a single question through the Self RAG pipeline.

    This function can be imported by tests or other modules.

    Args:
        question: The question to answer
        graph: Pre-built graph (if None, builds a new one)

    Returns:
        dict with keys:
            - "question": the original question
            - "answer": the generated answer
            - "retry_count": how many retries were needed (0 = first attempt worked)
    """
    # Build the graph if not provided
    if graph is None:
        graph = build_graph()

    # Set up the initial state
    # retry_count starts at 0 - no retries yet
    initial_state = {
        "question": question,
        "generation": "",
        "documents": [],
        "retry_count": 0,  # Start fresh, no retries yet
    }

    # Run the graph - it will loop internally if needed
    final_state = graph.invoke(initial_state)

    return {
        "question": question,
        "answer": final_state.get("generation", "No answer generated."),
        "retry_count": final_state.get("retry_count", 0),
    }


def print_result(result: dict):
    """Pretty-print the result of a Self RAG query, including retry info."""
    print("=" * 60)
    print(f"Question: {result['question']}")
    print("=" * 60)

    # Show retry information - this is unique to Self RAG
    retry_count = result["retry_count"]
    if retry_count == 0:
        print("\n  [Self-Reflection] Passed on first attempt!")
    else:
        print(f"\n  [Self-Reflection] Required {retry_count} retry(ies) to improve the answer.")

    print(f"\n--- Answer ---")
    print(result["answer"])
    print()


def main():
    """Main entry point: handles CLI args or interactive mode."""
    # Build the graph once (loading docs + creating vector store happens lazily)
    graph = build_graph()

    # Check if a question was passed as a command-line argument
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        result = run_query(question, graph=graph)
        print_result(result)
    else:
        # Interactive mode: keep asking questions until the user types 'quit'
        print("\nSelf RAG Interactive Mode")
        print("Type your question and press Enter. Type 'quit' to exit.")
        print("Watch for self-reflection steps and retries!\n")

        while True:
            try:
                question = input("Question: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if not question:
                continue
            if question.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break

            result = run_query(question, graph=graph)
            print_result(result)


if __name__ == "__main__":
    main()
