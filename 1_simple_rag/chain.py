"""
Simple RAG Chain - The most basic Retrieval-Augmented Generation pattern.

How it works:
    1. User asks a question
    2. We search our documents for relevant chunks (Retrieve)
    3. We send those chunks + the question to the LLM (Generate)
    4. The LLM answers using ONLY the retrieved context

This is the foundation that all other RAG methods build upon.
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

# Import shared utilities so we don't duplicate code across RAG methods
from shared.document_loader import load_and_split
from shared.vector_store import create_vector_store, get_retriever
from shared.llm import get_llm
from shared.prompts import RAG_PROMPT


def format_docs(docs):
    """
    Convert a list of Document objects into a single string.

    The retriever returns Document objects, but the prompt expects plain text.
    We join each document's text content with double newlines for readability.

    Args:
        docs: List of LangChain Document objects

    Returns:
        A single string with all document contents separated by blank lines
    """
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain():
    """
    Build a complete Simple RAG chain.

    Steps:
        1. Load sample documents and split them into chunks
        2. Store chunks in a ChromaDB vector store (in-memory)
        3. Create a retriever to find the 4 most relevant chunks
        4. Wire everything together with LangChain Expression Language (LCEL)

    Returns:
        tuple: (chain, retriever)
            - chain: The full RAG chain that takes a question and returns an answer
            - retriever: The retriever, so callers can also inspect source documents
    """
    # Step 1: Load documents and split into chunks
    # Chunks are small pieces of text (~500 chars) that fit in the LLM's context
    print("Loading and splitting documents...")
    chunks = load_and_split()
    print(f"  Created {len(chunks)} chunks from sample documents.")

    # Step 2: Store chunks in a vector database
    # ChromaDB converts each chunk into a numerical vector (embedding)
    # so we can search by meaning, not just keywords
    print("Creating vector store...")
    vector_store = create_vector_store(chunks, collection_name="simple_rag")

    # Step 3: Create a retriever that finds the top 4 most relevant chunks
    # k=4 is a good default: enough context without overwhelming the LLM
    retriever = get_retriever(vector_store, k=4)

    # Step 4: Build the LCEL chain
    # RunnableParallel runs the retriever and passthrough in parallel:
    #   - "context": retriever fetches relevant docs, then format_docs joins them
    #   - "question": RunnablePassthrough just passes the question string through
    # Then the prompt template fills in {context} and {question}
    # Then the LLM generates an answer
    # Then StrOutputParser extracts the text from the LLM response
    llm = get_llm()

    chain = (
        RunnableParallel(
            context=retriever | format_docs,
            question=RunnablePassthrough(),
        )
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    print("Simple RAG chain is ready!\n")
    return chain, retriever
