"""
Node functions for Self RAG.

Self RAG is like a student who writes an answer, then checks their own work:
    1. Retrieve relevant documents
    2. Grade each document for relevance (filter out junk)
    3. Generate an answer from the good documents
    4. Self-reflect: Is the answer grounded in the docs? (hallucination check)
    5. Self-reflect: Does the answer actually address the question? (quality check)
    6. If either check fails AND we haven't retried too many times, rewrite the
       query and try again from step 1

The retry_count is our safety net. Without it, a tricky question could cause
the graph to loop forever. We allow up to MAX_RETRIES (3) attempts before
giving up and returning the best answer we have.
"""

from langchain_core.output_parsers import StrOutputParser

from shared.llm import get_llm
from shared.prompts import (
    RAG_PROMPT,
    RELEVANCE_GRADER_PROMPT,
    HALLUCINATION_GRADER_PROMPT,
    ANSWER_GRADER_PROMPT,
    QUERY_REWRITER_PROMPT,
)
from shared.document_loader import load_and_split
from shared.vector_store import create_vector_store, get_retriever

# --- Constants ---
# Maximum number of retry attempts before we stop looping.
# Why 3? It's enough to improve most queries without wasting too many API calls.
# If 3 retries can't fix the answer, more probably won't help either.
MAX_RETRIES = 3

# --- Module-level vector store (lazy initialization) ---
# We use a module-level variable so the vector store is created once and reused.
# This avoids reloading documents and rebuilding embeddings on every query.
_retriever = None


def setup_vector_store():
    """
    Initialize the vector store and retriever (lazy, only runs once).

    This loads sample documents, splits them into chunks, creates embeddings,
    and stores them in ChromaDB. The retriever is cached at module level so
    subsequent calls are instant.

    Returns:
        A retriever that finds the 4 most relevant document chunks.
    """
    global _retriever

    if _retriever is None:
        print("Loading documents and creating vector store...")
        chunks = load_and_split()
        print(f"  Created {len(chunks)} chunks from sample documents.")

        vector_store = create_vector_store(chunks, collection_name="self_rag")
        _retriever = get_retriever(vector_store, k=4)
        print("Vector store is ready!\n")

    return _retriever


# =====================================================================
# NODE FUNCTIONS
# Each function takes the current state, does one job, and returns
# a dict of state updates. LangGraph merges these updates into the state.
# =====================================================================


def retrieve(state: dict) -> dict:
    """
    Retrieve relevant documents from the vector store.

    This is the first step: given a question, find the most relevant
    document chunks from our knowledge base.

    Args:
        state: Current graph state with 'question'

    Returns:
        Updated state with 'documents' filled in
    """
    print(f"--- RETRIEVE (attempt {state.get('retry_count', 0) + 1}) ---")
    question = state["question"]

    # Get the retriever (creates vector store on first call)
    retriever = setup_vector_store()

    # Retrieve relevant documents
    docs = retriever.invoke(question)

    # Convert Document objects to plain strings for easier processing
    documents = [doc.page_content for doc in docs]
    print(f"  Retrieved {len(documents)} documents")

    return {"documents": documents, "question": question}


def grade_documents(state: dict) -> dict:
    """
    Grade each retrieved document for relevance to the question.

    Not every retrieved document is actually useful. This step asks the LLM
    to evaluate each one: "Is this document relevant to the question?"
    We keep only the relevant ones to avoid confusing the answer generator.

    Args:
        state: Current graph state with 'question' and 'documents'

    Returns:
        Updated state with filtered 'documents' (only relevant ones kept)
    """
    print("--- GRADE DOCUMENTS ---")
    question = state["question"]
    documents = state["documents"]

    llm = get_llm()
    grader_chain = RELEVANCE_GRADER_PROMPT | llm | StrOutputParser()

    # Grade each document individually
    relevant_docs = []
    for i, doc in enumerate(documents):
        result = grader_chain.invoke({"document": doc, "question": question})
        grade = result.strip().lower()

        if "yes" in grade:
            print(f"  Document {i + 1}: RELEVANT")
            relevant_docs.append(doc)
        else:
            print(f"  Document {i + 1}: NOT RELEVANT (filtered out)")

    print(f"  Kept {len(relevant_docs)}/{len(documents)} documents")

    return {"documents": relevant_docs, "question": question}


def generate(state: dict) -> dict:
    """
    Generate an answer using the retrieved (and filtered) documents.

    This is the core RAG step: combine the relevant documents with the
    question and ask the LLM to produce an answer.

    Args:
        state: Current graph state with 'question' and 'documents'

    Returns:
        Updated state with 'generation' (the LLM's answer)
    """
    print("--- GENERATE ---")
    question = state["question"]
    documents = state["documents"]

    # Join all document contents into a single context string
    context = "\n\n".join(documents)

    llm = get_llm()
    rag_chain = RAG_PROMPT | llm | StrOutputParser()

    # Generate the answer
    generation = rag_chain.invoke({"context": context, "question": question})
    print(f"  Generated answer: {generation[:100]}...")

    return {"generation": generation}


def grade_hallucination(state: dict) -> dict:
    """
    Check if the generated answer is grounded in the retrieved documents.

    This is Self RAG's first self-reflection step. We ask the LLM:
    "Is this answer supported by the documents, or did you make stuff up?"

    This catches hallucinations - when the LLM generates plausible-sounding
    information that isn't actually in the source documents.

    Args:
        state: Current graph state with 'generation' and 'documents'

    Returns:
        Updated state with 'hallucination_grade' ("grounded" or "not_grounded")
    """
    print("--- CHECK HALLUCINATION ---")
    generation = state["generation"]
    documents = state["documents"]

    llm = get_llm()
    grader_chain = HALLUCINATION_GRADER_PROMPT | llm | StrOutputParser()

    # Ask: Is the generation grounded in the documents?
    documents_text = "\n\n".join(documents)
    result = grader_chain.invoke({
        "documents": documents_text,
        "generation": generation,
    })

    grade = result.strip().lower()

    if "yes" in grade:
        print("  Result: GROUNDED in documents")
        return {"hallucination_grade": "grounded"}
    else:
        print("  Result: NOT GROUNDED - answer contains hallucinations!")
        return {"hallucination_grade": "not_grounded"}


def grade_answer(state: dict) -> dict:
    """
    Check if the generated answer actually addresses the question.

    This is Self RAG's second self-reflection step. Even if the answer is
    grounded in documents (no hallucinations), it might not actually answer
    what the user asked. For example, the user asks about Python and the
    answer talks about Java - grounded but not useful.

    Args:
        state: Current graph state with 'question' and 'generation'

    Returns:
        Updated state with 'answer_grade' ("useful" or "not_useful")
    """
    print("--- CHECK ANSWER QUALITY ---")
    question = state["question"]
    generation = state["generation"]

    llm = get_llm()
    grader_chain = ANSWER_GRADER_PROMPT | llm | StrOutputParser()

    # Ask: Does this answer address the question?
    result = grader_chain.invoke({
        "question": question,
        "generation": generation,
    })

    grade = result.strip().lower()

    if "yes" in grade:
        print("  Result: Answer is USEFUL")
        return {"answer_grade": "useful"}
    else:
        print("  Result: Answer is NOT USEFUL - doesn't address the question")
        return {"answer_grade": "not_useful"}


def transform_query(state: dict) -> dict:
    """
    Rewrite the question to improve retrieval results.

    When the answer fails our quality checks, we don't just retry with the
    same question - we rewrite it! A rephrased question often retrieves
    different (hopefully better) documents.

    IMPORTANT: This function increments retry_count. This is our safety net
    against infinite loops. Every time we rewrite, retry_count goes up by 1.
    When it reaches MAX_RETRIES (3), the graph will stop looping.

    Args:
        state: Current graph state with 'question' and 'retry_count'

    Returns:
        Updated state with rewritten 'question' and incremented 'retry_count'
    """
    print("--- TRANSFORM QUERY ---")
    question = state["question"]
    retry_count = state.get("retry_count", 0)

    llm = get_llm()
    rewriter_chain = QUERY_REWRITER_PROMPT | llm | StrOutputParser()

    # Rewrite the question for better retrieval
    new_question = rewriter_chain.invoke({"question": question})

    # Increment retry_count - this is critical for preventing infinite loops!
    new_retry_count = retry_count + 1
    print(f"  Original: {question}")
    print(f"  Rewritten: {new_question}")
    print(f"  Retry count: {new_retry_count}/{MAX_RETRIES}")

    return {"question": new_question, "retry_count": new_retry_count}


# =====================================================================
# ROUTING / DECISION FUNCTIONS
# These functions decide which node to go to next based on the state.
# They return a string that maps to an edge in the graph.
# =====================================================================


def decide_after_hallucination(state: dict) -> str:
    """
    Decide what to do after the hallucination check.

    If the answer is grounded, proceed to check answer quality.
    If not grounded and we have retries left, rewrite the query and try again.
    If not grounded but we've used all retries, just end with what we have.

    Args:
        state: Current graph state

    Returns:
        "grade_answer" - answer is grounded, check if it's useful
        "transform_query" - not grounded, retry with rewritten query
        "end" - not grounded but out of retries
    """
    hallucination_grade = state.get("hallucination_grade", "not_grounded")
    retry_count = state.get("retry_count", 0)

    if hallucination_grade == "grounded":
        # Answer is grounded in docs, now check if it's actually useful
        print("  -> Proceeding to answer quality check")
        return "grade_answer"
    elif retry_count < MAX_RETRIES:
        # Not grounded, but we can still retry
        print(f"  -> Retrying (attempt {retry_count + 1}/{MAX_RETRIES})")
        return "transform_query"
    else:
        # Not grounded and out of retries - give up
        print(f"  -> Max retries ({MAX_RETRIES}) reached, ending")
        return "end"


def decide_after_grading(state: dict) -> str:
    """
    Decide what to do after the answer quality check.

    If the answer is useful, we're done!
    If not useful and we have retries left, rewrite the query and try again.
    If not useful but out of retries, end with what we have.

    Args:
        state: Current graph state

    Returns:
        "end" - answer is useful OR out of retries
        "transform_query" - not useful, retry with rewritten query
    """
    answer_grade = state.get("answer_grade", "not_useful")
    retry_count = state.get("retry_count", 0)

    if answer_grade == "useful":
        # Great! The answer addresses the question. We're done.
        print("  -> Answer is useful, finishing")
        return "end"
    elif retry_count < MAX_RETRIES:
        # Answer doesn't address the question, but we can retry
        print(f"  -> Answer not useful, retrying (attempt {retry_count + 1}/{MAX_RETRIES})")
        return "transform_query"
    else:
        # Not useful but out of retries - return what we have
        print(f"  -> Max retries ({MAX_RETRIES}) reached, ending with best effort")
        return "end"
