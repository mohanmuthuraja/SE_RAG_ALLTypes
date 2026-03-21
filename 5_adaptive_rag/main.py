"""
Adaptive RAG - Standalone Entry Point

The most advanced RAG method in this guide!  Adaptive RAG automatically
picks the best strategy for each question:
    - Vectorstore retrieval for knowledge-base topics
    - Web search for current events or unknown topics
    - Direct LLM answer for simple questions (greetings, math, etc.)

It then validates the answer using Corrective RAG (document grading) and
Self-RAG (hallucination + answer quality checks), retrying if needed.

Usage:
    python main.py "What is machine learning?"
    python main.py "What happened in the news today?"
    python main.py "Hello, how are you?"
    python main.py                              # starts interactive mode
"""

import os
import sys

# ---------------------------------------------------------------------------
# Path setup: add project root so we can import from 'shared'
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Also add this directory so graph.py / nodes.py can find each other
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from graph import build_graph


def run_query(question: str, graph=None) -> dict:
    """
    Run a single question through the Adaptive RAG pipeline.

    This function can be imported by tests or other modules.

    Args:
        question: The question to answer
        graph: Pre-built compiled graph (if None, builds a new one)

    Returns:
        dict with the full final state, including:
            - "question": the (possibly rewritten) question
            - "generation": the generated answer
            - "datasource": which route was taken
            - "documents": the documents used
            - "retry_count": how many retries were needed
    """
    if graph is None:
        graph = build_graph()

    # Initial state -- all fields must be present
    initial_state = {
        "question": question,
        "generation": "",
        "documents": [],
        "datasource": "",
        "web_search_needed": "no",
        "retry_count": 0,
    }

    # Run the graph -- it will route, retrieve/search, generate, and validate
    result = graph.invoke(initial_state)
    return result


def print_result(result: dict):
    """Pretty-print the result of an Adaptive RAG query."""
    print("\n" + "=" * 60)
    print(f"Question  : {result.get('question', 'N/A')}")
    print(f"Route     : {result.get('datasource', 'N/A')}")
    print(f"Retries   : {result.get('retry_count', 0)}")
    print("=" * 60)

    docs = result.get("documents", [])
    if docs:
        print(f"\n--- Documents Used ({len(docs)}) ---")
        for i, doc in enumerate(docs, 1):
            preview = doc[:150].replace("\n", " ")
            print(f"  [{i}] {preview}...")

    print(f"\n--- Answer ---")
    print(result.get("generation", "No answer generated."))
    print()


def main():
    """Main entry point: handles CLI args or interactive mode."""
    # Build the graph once (the vector store is lazily initialised on first use)
    graph = build_graph()

    if len(sys.argv) > 1:
        # Question passed on the command line
        question = " ".join(sys.argv[1:])
        result = run_query(question, graph=graph)
        print_result(result)
    else:
        # Interactive mode
        print("Adaptive RAG Interactive Mode")
        print("This is the most advanced method -- it automatically picks the")
        print("best strategy (vectorstore / web search / direct) for each query.")
        print("Type your question and press Enter.  Type 'quit' to exit.\n")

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
