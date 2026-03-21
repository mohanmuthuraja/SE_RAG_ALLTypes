"""
Node functions for Corrective RAG.

Each function here is a "node" in the LangGraph workflow.
Nodes receive the current state, do some work, and return state updates.

The key idea of Corrective RAG (CRAG):
1. Retrieve documents from the vector store
2. Grade each document for relevance
3. If any document is irrelevant, rewrite the query and search the web
4. Generate the final answer from all relevant documents
"""

import sys
import os

# Add the project root to the path so we can import shared modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.llm import get_llm
from shared.prompts import RAG_PROMPT, RELEVANCE_GRADER_PROMPT, QUERY_REWRITER_PROMPT
from shared.web_search import web_search
from shared.document_loader import load_and_split
from shared.vector_store import create_vector_store, get_retriever


# ---------------------------------------------------------------------------
# Module-level vector store (lazily initialized)
# ---------------------------------------------------------------------------
# We keep the vector store at module level so it's created once and reused
# across multiple queries. The first call to setup_vector_store() builds it.
_vector_store = None


def setup_vector_store():
    """
    Initialize the vector store by loading sample documents and indexing them.

    This is called lazily - only when the first query comes in.
    After that, the vector store is reused for all subsequent queries.

    Returns:
        The initialized Chroma vector store instance.
    """
    global _vector_store
    if _vector_store is None:
        print("Loading and indexing documents (first time only)...")
        # Load sample documents and split them into chunks
        chunks = load_and_split()
        # Create an in-memory vector store from the chunks
        _vector_store = create_vector_store(chunks, collection_name="corrective_rag")
        print(f"Indexed {len(chunks)} document chunks.")
    return _vector_store


# ---------------------------------------------------------------------------
# Node 1: Retrieve documents from the vector store
# ---------------------------------------------------------------------------
def retrieve(state: dict) -> dict:
    """
    Retrieve relevant documents from the vector store.

    This is the first step - we take the user's question and find
    the most similar document chunks in our vector store.

    Args:
        state: Current graph state with the user's question.

    Returns:
        Updated state with retrieved documents.
    """
    print("--- RETRIEVE: Searching vector store ---")
    question = state["question"]

    # Make sure the vector store is ready
    vs = setup_vector_store()
    retriever = get_retriever(vs)

    # Retrieve the most relevant documents
    docs = retriever.invoke(question)

    # Convert Document objects to strings for the state
    doc_contents = [doc.page_content for doc in docs]
    print(f"  Retrieved {len(doc_contents)} documents.")

    return {"documents": doc_contents, "question": question}


# ---------------------------------------------------------------------------
# Node 2: Grade each document for relevance
# ---------------------------------------------------------------------------
def grade_documents(state: dict) -> dict:
    """
    Grade each retrieved document for relevance to the question.

    This is the "corrective" part of CRAG. We ask the LLM to check
    whether each document is actually relevant. If any document is
    irrelevant, we flag that a web search is needed as a fallback.

    Args:
        state: Current graph state with question and documents.

    Returns:
        Updated state with only relevant documents and web_search_needed flag.
    """
    print("--- GRADE: Checking document relevance ---")
    question = state["question"]
    documents = state["documents"]

    llm = get_llm()

    # We'll keep only the relevant documents
    relevant_docs = []
    web_search_needed = "no"

    for i, doc in enumerate(documents):
        # Ask the LLM: "Is this document relevant to the question?"
        grading_chain = RELEVANCE_GRADER_PROMPT | llm
        result = grading_chain.invoke({"document": doc, "question": question})

        # Parse the yes/no response from the LLM
        grade = result.content.strip().lower()

        if "yes" in grade:
            print(f"  Document {i + 1}: RELEVANT")
            relevant_docs.append(doc)
        else:
            print(f"  Document {i + 1}: NOT RELEVANT")
            # If any document is irrelevant, we should supplement with web search
            web_search_needed = "yes"

    print(f"  Kept {len(relevant_docs)}/{len(documents)} documents.")
    if web_search_needed == "yes":
        print("  Web search will be triggered to supplement results.")

    return {
        "documents": relevant_docs,
        "question": question,
        "web_search_needed": web_search_needed,
    }


# ---------------------------------------------------------------------------
# Node 3: Rewrite the query for better web search results
# ---------------------------------------------------------------------------
def transform_query(state: dict) -> dict:
    """
    Rewrite the question to get better web search results.

    When our vector store documents aren't fully relevant, we rewrite
    the question to be more specific before searching the web.

    Args:
        state: Current graph state with the original question.

    Returns:
        Updated state with the rewritten question.
    """
    print("--- TRANSFORM QUERY: Rewriting question ---")
    question = state["question"]

    llm = get_llm()
    rewrite_chain = QUERY_REWRITER_PROMPT | llm
    result = rewrite_chain.invoke({"question": question})

    new_question = result.content.strip()
    print(f"  Original:  {question}")
    print(f"  Rewritten: {new_question}")

    return {"question": new_question}


# ---------------------------------------------------------------------------
# Node 4: Search the web for additional information
# ---------------------------------------------------------------------------
def web_search_node(state: dict) -> dict:
    """
    Search the web and add results to our document collection.

    This is the fallback when vector store documents aren't relevant enough.
    We search the web and append the results to our existing documents.

    Args:
        state: Current graph state with the (possibly rewritten) question.

    Returns:
        Updated state with web search results appended to documents.
    """
    print("--- WEB SEARCH: Searching the web ---")
    question = state["question"]
    documents = state.get("documents", [])

    # Use the shared web search module (Tavily or DuckDuckGo)
    web_results = web_search(question)

    # Append web results to our existing documents
    web_doc_contents = [doc.page_content for doc in web_results]
    documents = documents + web_doc_contents

    print(f"  Found {len(web_doc_contents)} web results.")
    print(f"  Total documents now: {len(documents)}")

    return {"documents": documents}


# ---------------------------------------------------------------------------
# Node 5: Generate the final answer
# ---------------------------------------------------------------------------
def generate(state: dict) -> dict:
    """
    Generate the final answer using the LLM and all collected documents.

    This is the last step - we combine all relevant documents (from the
    vector store and/or web search) and ask the LLM to answer the question.

    Args:
        state: Current graph state with question and all documents.

    Returns:
        Updated state with the generated answer.
    """
    print("--- GENERATE: Creating answer ---")
    question = state["question"]
    documents = state["documents"]

    # Join all documents into a single context string
    context = "\n\n".join(documents)

    # Use the RAG prompt to generate the answer
    llm = get_llm()
    rag_chain = RAG_PROMPT | llm
    result = rag_chain.invoke({"context": context, "question": question})

    generation = result.content.strip()
    print(f"  Answer generated ({len(generation)} chars).")

    return {"generation": generation}


# ---------------------------------------------------------------------------
# Routing function: decide whether to web search or generate directly
# ---------------------------------------------------------------------------
def decide_to_generate(state: dict) -> str:
    """
    Routing function that decides the next step after grading documents.

    If any documents were filtered out (web_search_needed == "yes"),
    we route to query rewriting + web search. Otherwise, we go
    straight to generation.

    Args:
        state: Current graph state with the web_search_needed flag.

    Returns:
        "web_search" if web search is needed, "generate" otherwise.
    """
    if state.get("web_search_needed", "no") == "yes":
        print("--- DECISION: Web search needed ---")
        return "web_search"
    else:
        print("--- DECISION: All documents relevant, generating ---")
        return "generate"
