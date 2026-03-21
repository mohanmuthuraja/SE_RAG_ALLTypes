"""
Node functions for Web Search RAG.

Each function here is a "node" in our LangGraph workflow.
A node takes the current state, does some work, and returns updates to the state.

The flow is:
  1. web_search_node     - Search the web for relevant info
  2. retrieve_from_vectorstore - Also check our local knowledge base
  3. combine_sources     - Merge and deduplicate results from both sources
  4. generate            - Use the LLM to answer based on all gathered context
"""

from shared.web_search import web_search
from shared.llm import get_llm
from shared.prompts import RAG_PROMPT
from shared.document_loader import load_and_split
from shared.vector_store import create_vector_store, get_retriever

# ---------------------------------------------------------------------------
# Module-level variable for the vector store.
# We use "lazy initialization" -- the vector store is only created the first
# time it's needed.  This avoids loading data and computing embeddings every
# time the module is imported (e.g., during tests).
# ---------------------------------------------------------------------------
_vector_store = None


def setup_vector_store():
    """
    Lazily create the vector store from sample documents.

    On the first call this loads sample data, splits it into chunks, and
    builds an in-memory ChromaDB vector store.  Subsequent calls return
    the same store without re-building it.

    Returns:
        A retriever backed by the vector store.
    """
    global _vector_store
    if _vector_store is None:
        # Load sample text files and split them into small chunks
        documents = load_and_split()
        # Build an in-memory vector store from those chunks
        _vector_store = create_vector_store(documents, collection_name="web_search_rag")
    return get_retriever(_vector_store)


# ---------------------------------------------------------------------------
# Node 1: Web Search
# ---------------------------------------------------------------------------
def web_search_node(state: dict) -> dict:
    """
    Search the web for information related to the user's question.

    This is the *primary* retrieval source in Web Search RAG.
    It calls the shared web_search helper (Tavily or DuckDuckGo)
    and stores the results as a list of content strings.

    Args:
        state: Current graph state containing the question.

    Returns:
        Updated state with search_results populated.
    """
    print("--- Node: Web Search ---")
    question = state["question"]

    # Call the shared web search function (returns list of Document objects)
    results = web_search(question, max_results=3)

    # Extract the text content from each Document
    search_results = [doc.page_content for doc in results]

    print(f"  Found {len(search_results)} web results")
    return {"search_results": search_results}


# ---------------------------------------------------------------------------
# Node 2: Retrieve from Vector Store
# ---------------------------------------------------------------------------
def retrieve_from_vectorstore(state: dict) -> dict:
    """
    Retrieve relevant documents from the local vector store.

    This is the *supplementary* retrieval source.  By also checking our
    local knowledge base we can combine curated content with fresh web
    results for a more complete answer.

    Args:
        state: Current graph state containing the question.

    Returns:
        Updated state with documents populated from the vector store.
    """
    print("--- Node: Retrieve from Vector Store ---")
    question = state["question"]

    # Get (or create) the retriever
    retriever = setup_vector_store()

    # Retrieve relevant chunks from the local knowledge base
    docs = retriever.invoke(question)

    # Store only the text content
    documents = [doc.page_content for doc in docs]

    print(f"  Found {len(documents)} documents from vector store")
    return {"documents": documents}


# ---------------------------------------------------------------------------
# Node 3: Combine Sources
# ---------------------------------------------------------------------------
def combine_sources(state: dict) -> dict:
    """
    Merge web search results and vector store documents, removing duplicates.

    Deduplication is important because the same information may appear in
    both sources.  We use a simple approach: skip any text that is already
    in the combined list.

    Args:
        state: Current graph state with search_results and documents.

    Returns:
        Updated state with documents containing the merged, deduplicated list.
    """
    print("--- Node: Combine Sources ---")

    # Get results from both sources (default to empty lists)
    search_results = state.get("search_results", [])
    vector_docs = state.get("documents", [])

    # Merge and deduplicate -- web results first, then vector store docs
    seen = set()
    combined = []
    for text in search_results + vector_docs:
        # Use the text itself as the dedup key (strip whitespace for safety)
        key = text.strip()
        if key and key not in seen:
            seen.add(key)
            combined.append(text)

    print(f"  Combined: {len(search_results)} web + {len(vector_docs)} local "
          f"= {len(combined)} unique documents")
    return {"documents": combined}


# ---------------------------------------------------------------------------
# Node 4: Generate Answer
# ---------------------------------------------------------------------------
def generate(state: dict) -> dict:
    """
    Generate a final answer using the LLM with all combined documents as context.

    This node takes the deduplicated documents, joins them into a single
    context string, and passes them to the LLM along with the original
    question using the shared RAG_PROMPT template.

    Args:
        state: Current graph state with question and documents.

    Returns:
        Updated state with the generation (answer) field populated.
    """
    print("--- Node: Generate Answer ---")
    question = state["question"]
    documents = state.get("documents", [])

    # Join all document texts into one context block
    context = "\n\n---\n\n".join(documents)

    # Create the prompt and invoke the LLM
    llm = get_llm()
    rag_chain = RAG_PROMPT | llm
    result = rag_chain.invoke({"context": context, "question": question})

    # The LLM returns an AIMessage; extract its text content
    generation = result.content
    print(f"  Generated answer ({len(generation)} chars)")
    return {"generation": generation}
