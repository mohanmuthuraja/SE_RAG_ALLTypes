"""
Simple RAG - Standalone Entry Point

Run this file to ask questions against your sample documents using the
simplest RAG approach: Retrieve relevant chunks, then Generate an answer.

Usage:
    python main.py "What is machine learning?"
    python main.py                              # starts interactive mode
"""

import os
import sys

# Add the project root to Python's path so we can import from 'shared'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chain import build_rag_chain


def run_query(question: str, chain=None, retriever=None):
    """
    Run a single question through the Simple RAG pipeline.

    This function can be imported by tests or other modules.

    Args:
        question: The question to answer
        chain: Pre-built chain (if None, builds a new one)
        retriever: Pre-built retriever (if None, builds a new one)

    Returns:
        dict with keys:
            - "question": the original question
            - "answer": the generated answer
            - "source_docs": list of retrieved Document objects
    """
    # Build the chain if not provided
    if chain is None or retriever is None:
        chain, retriever = build_rag_chain()

    # Retrieve source documents so we can show them to the user
    source_docs = retriever.invoke(question)

    # Generate the answer using the full chain
    answer = chain.invoke(question)

    return {
        "question": question,
        "answer": answer,
        "source_docs": source_docs,
    }


def print_result(result: dict):
    """Pretty-print the result of a RAG query."""
    print("=" * 60)
    print(f"Question: {result['question']}")
    print("=" * 60)

    print("\n--- Retrieved Documents ---")
    for i, doc in enumerate(result["source_docs"], 1):
        source = doc.metadata.get("source", "unknown")
        # Show a short preview of each chunk
        preview = doc.page_content[:150].replace("\n", " ")
        print(f"  [{i}] ({os.path.basename(source)}) {preview}...")

    print(f"\n--- Answer ---")
    print(result["answer"])
    print()


def main():
    """Main entry point: handles CLI args or interactive mode."""
    # Build the chain once (loading docs + creating vector store)
    chain, retriever = build_rag_chain()

    # Check if a question was passed as a command-line argument
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        result = run_query(question, chain=chain, retriever=retriever)
        print_result(result)
    else:
        # Interactive mode: keep asking questions until the user types 'quit'
        print("Simple RAG Interactive Mode")
        print("Type your question and press Enter. Type 'quit' to exit.\n")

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

            result = run_query(question, chain=chain, retriever=retriever)
            print_result(result)


if __name__ == "__main__":
    main()
