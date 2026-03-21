# Self RAG - Self-Reflective Retrieval-Augmented Generation

## What is Self RAG?

Self RAG is a RAG method that **checks its own work** before returning an answer. Think of it like a student who writes an essay, then re-reads it to check:

1. **"Did I make anything up?"** (Hallucination check) - Is my answer actually supported by the source documents, or did I invent facts?
2. **"Did I answer the right question?"** (Answer quality check) - Does my response actually address what was asked?

If either check fails, Self RAG **rewrites the question** and tries again, up to 3 times. This self-reflection loop is what makes it "self" RAG.

## Why Self-Reflection Matters

Regular RAG has a blind spot: it generates an answer and hopes for the best. Problems include:

- **Hallucinations**: The LLM might generate plausible-sounding facts that aren't in the documents
- **Off-topic answers**: The answer might be factually correct but not address the actual question
- **Poor retrieval**: The initial search might miss the best documents

Self RAG catches these issues by adding a feedback loop. If something is wrong, it doesn't just fail silently -- it actively tries to fix the problem by reformulating the query.

## Flow Diagram

```
                    START
                      |
                      v
              +---------------+
              |   retrieve    |<--------------------------+
              +---------------+                           |
                      |                                   |
                      v                                   |
              +---------------+                           |
              | grade_documents|                          |
              +---------------+                           |
                      |                                   |
                      v                                   |
              +---------------+                           |
              |   generate    |                           |
              +---------------+                           |
                      |                                   |
                      v                                   |
          +---------------------+                         |
          | grade_hallucination |                         |
          +---------------------+                         |
            |         |        |                          |
        grounded  not_grounded |                          |
            |     (retries?)   no retries                 |
            |         |           |                       |
            v         |          END                      |
     +-------------+  |                                   |
     | grade_answer|  +--------->+                        |
     +-------------+             |                        |
        |         |              |                        |
      useful   not_useful        |                        |
        |      (retries?)        |                        |
        v         |    |         |                        |
       END        |   END        |                        |
                  |  (no retries)|                        |
                  v              v                        |
              +-------------------+                       |
              |  transform_query  |--->retry_count++ -----+
              +-------------------+
                  (max 3 retries)
```

## The retry_count Safety Net

The `retry_count` field in the state is **critical**. Without it, a tricky question could cause the graph to loop forever:

- Question retrieves poor documents -> bad answer -> fails check -> rewrite -> still poor -> fails again -> rewrite -> ...

`retry_count` starts at 0 and increments each time `transform_query` runs. When it reaches `MAX_RETRIES` (3), the graph stops looping and returns the best answer it has, even if imperfect. Three retries is a good balance between thoroughness and cost (each retry uses multiple LLM API calls).

## Files

| File | Purpose |
|------|---------|
| `state.py` | GraphState TypedDict with retry_count |
| `nodes.py` | All node functions + routing decisions |
| `graph.py` | LangGraph StateGraph with reflection loop |
| `main.py` | Standalone entry point (CLI + interactive) |
| `test_self_rag.py` | pytest tests for routing and retry logic |

## How to Run

```bash
# Make sure you're in the project root and have set up your .env file
cd "RAG Complete Guide"

# Run with a question
python 4_self_rag/main.py "What is machine learning?"

# Interactive mode
python 4_self_rag/main.py

# Run tests (no API keys needed - tests use mocks)
pytest 4_self_rag/test_self_rag.py -v
```

## When to Use Self RAG

**Use Self RAG when:**
- Accuracy is critical (medical, legal, financial domains)
- You need to minimize hallucinations
- You can afford the extra LLM calls (2-4x more than Simple RAG)
- Your documents might not always have the perfect answer

**Don't use Self RAG when:**
- Speed is the top priority (the reflection loop adds latency)
- Cost is a major concern (more LLM calls = higher cost)
- Your questions are simple and well-covered by your documents
- Simple RAG already gives good enough results

## How It Compares

| Method | Hallucination Check | Answer Quality Check | Query Rewriting | Retries |
|--------|--------------------|--------------------|-----------------|---------|
| Simple RAG | No | No | No | No |
| Corrective RAG | No | No | Yes | No |
| **Self RAG** | **Yes** | **Yes** | **Yes** | **Yes (max 3)** |
