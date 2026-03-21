"""
Node functions for Adaptive RAG.

This is the CAPSTONE method -- it brings together every technique from the
previous RAG methods into one unified pipeline:

    1. Simple RAG      --> retrieve + generate (our "retrieve" and "generate" nodes)
    2. Corrective RAG  --> grade documents, fall back to web search if needed
    3. Self RAG        --> check for hallucinations, verify answer quality, retry
    4. Web Search RAG  --> dedicated web search path
    5. Adaptive RAG    --> intelligent ROUTING to pick the best strategy per query

Each function below is a "node" in a LangGraph StateGraph.
Nodes receive the current state, do one focused task, and return state updates.

Routing functions (prefixed with "route_") return a string that tells the graph
which edge to follow -- they do NOT update the state themselves.
"""

from shared.llm import get_llm
from shared.prompts import (
    RAG_PROMPT,
    RELEVANCE_GRADER_PROMPT,
    HALLUCINATION_GRADER_PROMPT,
    ANSWER_GRADER_PROMPT,
    QUERY_REWRITER_PROMPT,
    ROUTER_PROMPT,
)
from shared.web_search import web_search
from shared.document_loader import load_and_split
from shared.vector_store import create_vector_store, get_retriever

# ---------------------------------------------------------------------------
# Module-level lazy vector store
# ---------------------------------------------------------------------------
# We build the vector store only once, the first time someone calls retrieve().
# This avoids reloading documents on every single query.

_vector_store = None
MAX_RETRIES = 3  # Safety limit -- never retry more than this many times


def _get_retriever():
    """
    Lazily create (or reuse) the vector store and return a retriever.

    Why lazy?  Building the vector store loads files and computes embeddings,
    which takes a few seconds.  We only want to pay that cost if the router
    actually sends the query to the vectorstore path.
    """
    global _vector_store
    if _vector_store is None:
        # Load sample documents, split into chunks, and index them
        chunks = load_and_split()
        _vector_store = create_vector_store(chunks)
    return get_retriever(_vector_store)


# ===================================================================
# NODE FUNCTIONS -- each one does ONE job and returns state updates
# ===================================================================


def route_query(state: dict) -> dict:
    """
    Use the LLM to classify the question into one of three categories:
        - "vectorstore"  : topic is in our knowledge base
        - "web_search"   : topic needs live web information
        - "direct"       : simple question the LLM can answer on its own

    This is what makes Adaptive RAG "adaptive" -- instead of always doing the
    same thing, it picks the BEST strategy for each question.
    """
    print("--- ROUTE QUERY ---")
    question = state["question"]

    # Ask the LLM to choose a route
    llm = get_llm()
    chain = ROUTER_PROMPT | llm
    result = chain.invoke({"question": question})

    # The LLM returns one word; normalise it
    datasource = result.content.strip().lower()

    # Make sure we got a valid route; default to vectorstore if unclear
    if datasource not in ("vectorstore", "web_search", "direct"):
        print(f"  Router returned unexpected value '{datasource}', defaulting to vectorstore")
        datasource = "vectorstore"

    print(f"  Routed to: {datasource}")
    return {"datasource": datasource}


def retrieve(state: dict) -> dict:
    """
    Retrieve documents from the vector store that are relevant to the question.

    This is the same retrieval step used in Simple RAG and Corrective RAG.
    """
    print("--- RETRIEVE FROM VECTORSTORE ---")
    question = state["question"]

    retriever = _get_retriever()
    docs = retriever.invoke(question)

    # Store document contents as plain strings (easier to pass around)
    return {"documents": [doc.page_content for doc in docs]}


def web_search_node(state: dict) -> dict:
    """
    Search the web for information about the question.

    Used when:
      - The router sends the query directly here, OR
      - The document grader decided our vectorstore docs are not relevant
    """
    print("--- WEB SEARCH ---")
    question = state["question"]

    results = web_search(question, max_results=3)
    web_docs = [doc.page_content for doc in results]

    # Combine with any existing documents (in case we already had some)
    existing = state.get("documents", [])
    return {"documents": existing + web_docs}


def grade_documents(state: dict) -> dict:
    """
    Grade each retrieved document for relevance to the question.

    This comes from the Corrective RAG pattern:
      - Keep only documents that are actually relevant
      - If we filter out too many, flag that we need web search

    Returns updated documents list and web_search_needed flag.
    """
    print("--- GRADE DOCUMENTS ---")
    question = state["question"]
    documents = state.get("documents", [])

    llm = get_llm()
    chain = RELEVANCE_GRADER_PROMPT | llm

    relevant_docs = []
    for doc in documents:
        result = chain.invoke({"question": question, "document": doc})
        grade = result.content.strip().lower()

        if "yes" in grade:
            print(f"  Document RELEVANT (kept)")
            relevant_docs.append(doc)
        else:
            print(f"  Document NOT relevant (filtered out)")

    # If we lost ALL documents, we definitely need web search
    web_search_needed = "yes" if len(relevant_docs) == 0 else "no"
    print(f"  Kept {len(relevant_docs)}/{len(documents)} documents, web_search_needed={web_search_needed}")

    return {"documents": relevant_docs, "web_search_needed": web_search_needed}


def generate(state: dict) -> dict:
    """
    Generate an answer using the LLM and the retrieved/searched documents.

    This is the core generation step, same as in every RAG method.
    The context is built by joining all document strings together.
    """
    print("--- GENERATE ---")
    question = state["question"]
    documents = state.get("documents", [])

    # Build context from all documents
    context = "\n\n".join(documents) if documents else "No context available."

    llm = get_llm()
    chain = RAG_PROMPT | llm
    result = chain.invoke({"context": context, "question": question})

    return {"generation": result.content}


def transform_query(state: dict) -> dict:
    """
    Rewrite the question to improve retrieval results.

    This comes from the Self-RAG pattern: if documents were not relevant or
    the answer was poor, we rewrite the question and try again.
    Also increments retry_count to prevent infinite loops.
    """
    print("--- TRANSFORM QUERY ---")
    question = state["question"]
    retry_count = state.get("retry_count", 0)

    llm = get_llm()
    chain = QUERY_REWRITER_PROMPT | llm
    result = chain.invoke({"question": question})

    new_question = result.content.strip()
    print(f"  Original : {question}")
    print(f"  Rewritten: {new_question}")

    return {"question": new_question, "retry_count": retry_count + 1}


def grade_hallucination(state: dict) -> dict:
    """
    Check whether the generated answer is grounded in the documents.

    From the Self-RAG pattern: we want to make sure the LLM did not
    "hallucinate" facts that are not in the source material.

    Stores the result in the generation field as-is (no change) but we
    use the grade in decide_after_generation to route.
    """
    print("--- GRADE HALLUCINATION ---")
    documents = state.get("documents", [])
    generation = state.get("generation", "")

    llm = get_llm()
    chain = HALLUCINATION_GRADER_PROMPT | llm

    docs_text = "\n\n".join(documents) if documents else ""
    result = chain.invoke({"documents": docs_text, "generation": generation})
    grade = result.content.strip().lower()

    is_grounded = "yes" in grade
    print(f"  Grounded in documents: {is_grounded}")

    # We store the hallucination grade in web_search_needed to signal
    # to the next routing function.  "no" = grounded (good), "yes" = retry.
    # This reuses the field to avoid adding more state keys.
    return {"web_search_needed": "no" if is_grounded else "yes"}


def grade_answer(state: dict) -> dict:
    """
    Check whether the generated answer actually addresses the question.

    From the Self-RAG pattern: even if the answer is grounded, it might
    not be USEFUL.  This node checks answer quality.
    """
    print("--- GRADE ANSWER ---")
    question = state["question"]
    generation = state.get("generation", "")

    llm = get_llm()
    chain = ANSWER_GRADER_PROMPT | llm
    result = chain.invoke({"question": question, "generation": generation})
    grade = result.content.strip().lower()

    is_useful = "yes" in grade
    print(f"  Answer addresses question: {is_useful}")

    # If the answer is NOT useful, flag that we need to retry
    if not is_useful:
        return {"web_search_needed": "yes"}
    return {"web_search_needed": "no"}


def direct_answer(state: dict) -> dict:
    """
    Answer simple questions directly with the LLM, no retrieval needed.

    This is the "direct" route -- for greetings, math, or trivial questions
    where looking up documents would be overkill.
    """
    print("--- DIRECT ANSWER (no retrieval) ---")
    question = state["question"]

    llm = get_llm()
    result = llm.invoke(question)

    return {"generation": result.content, "documents": []}


# ===================================================================
# ROUTING FUNCTIONS -- return a string to pick the next edge
# ===================================================================


def route_datasource(state: dict) -> str:
    """
    Route based on the datasource field set by route_query.

    Returns:
        "vectorstore"  --> go to retrieve node
        "web_search"   --> go to web_search_node
        "direct"       --> go to direct_answer node
    """
    datasource = state.get("datasource", "vectorstore")
    print(f"--- ROUTE DATASOURCE --> {datasource} ---")
    return datasource


def route_after_grading(state: dict) -> str:
    """
    After grading documents, decide what to do next.

    Returns:
        "generate"    --> documents are good enough, generate an answer
        "web_search"  --> documents were filtered out, try web search instead
    """
    web_search_needed = state.get("web_search_needed", "no")

    if web_search_needed == "yes":
        print("--- ROUTE: documents not relevant --> web search ---")
        return "web_search"
    else:
        print("--- ROUTE: documents relevant --> generate ---")
        return "generate"


def decide_after_generation(state: dict) -> str:
    """
    After generating + grading, decide whether we are done or need to retry.

    This is the Self-RAG quality loop:
      - If the answer is grounded AND useful --> "end" (we are done!)
      - If not, and we have retries left     --> "retry" (transform query & try again)
      - If we have exhausted retries         --> "end" (return what we have)

    Returns:
        "end"   --> finish, return the answer
        "retry" --> rewrite the query and try again
    """
    web_search_needed = state.get("web_search_needed", "no")
    retry_count = state.get("retry_count", 0)

    if web_search_needed == "no":
        # Answer is good!
        print("--- DECISION: answer is good --> END ---")
        return "end"

    if retry_count >= MAX_RETRIES:
        # We have tried enough times; return what we have
        print(f"--- DECISION: max retries ({MAX_RETRIES}) reached --> END ---")
        return "end"

    # Answer was not good enough, retry
    print(f"--- DECISION: answer needs improvement --> RETRY (attempt {retry_count + 1}) ---")
    return "retry"
