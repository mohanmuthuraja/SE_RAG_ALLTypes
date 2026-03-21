# 3. Web Search RAG

## What is Web Search RAG?

Web Search RAG is a Retrieval-Augmented Generation method that uses **web search as a primary or supplementary retrieval source** alongside a local vector store.

Traditional RAG only retrieves from a local knowledge base, which means it cannot answer questions about recent events, breaking news, or topics outside its stored documents. Web Search RAG solves this by querying the internet for fresh, up-to-date information and combining it with local knowledge.

**Key idea:** Instead of choosing between web search OR local retrieval, we use BOTH and merge the results for the best of both worlds.

## Flow Diagram

```
                    Web Search RAG Pipeline
                    =======================

    +----------+     +------------------+     +------------------------+
    |  START   | --> | web_search_node  | --> | retrieve_from_         |
    | (question|     | (search the web) |     | vectorstore            |
    |  input)  |     +------------------+     | (search local docs)    |
    +----------+              |               +------------------------+
                              |                          |
                              v                          v
                        +-----------+            +-----------+
                        | Web       |            | Vector    |
                        | Results   |            | Store     |
                        +-----------+            | Results   |
                              |                  +-----------+
                              |                       |
                              v                       v
                        +---------------------------+
                        |     combine_sources       |
                        | (merge + deduplicate)     |
                        +---------------------------+
                                    |
                                    v
                            +------------+
                            |  generate  |
                            | (LLM call) |
                            +------------+
                                    |
                                    v
                               +--------+
                               |  END   |
                               | (answer)|
                               +--------+
```

## When to Use Web Search RAG

Use this method when:

- **Current events** -- Questions about recent news, developments, or time-sensitive topics that would not be in a static knowledge base.
- **Topics not in your knowledge base** -- When your local documents do not cover the subject the user is asking about.
- **Supplementary context** -- When your local documents have partial information and web results can fill the gaps.
- **Fact verification** -- Cross-referencing local knowledge with up-to-date web sources.

Do NOT use this method when:

- Your knowledge base fully covers the topic (simple RAG is faster and cheaper).
- You need answers from proprietary/internal documents only (web search would add noise).
- You are in an air-gapped or offline environment.

## How to Run

### Prerequisites

1. Make sure you have installed the project dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set your API keys in a `.env` file at the project root:
   ```
   OPENAI_API_KEY=your-openai-key
   TAVILY_API_KEY=your-tavily-key   # optional, falls back to DuckDuckGo
   ```

### Run the Pipeline

```bash
# From the project root directory:

# Run with the default question
python 3_web_search_rag/main.py

# Run with a custom question
python 3_web_search_rag/main.py "What are the latest developments in AI?"
```

### Run the Tests

Tests do NOT require API keys -- they mock all external calls.

```bash
# Run all tests
pytest 3_web_search_rag/test_web_search_rag.py -v

# Run a specific test class
pytest 3_web_search_rag/test_web_search_rag.py::TestCombineSources -v
```

## Files in This Module

| File | Purpose |
|------|---------|
| `state.py` | Defines the `GraphState` TypedDict (the data flowing through the graph) |
| `nodes.py` | Node functions: web search, vector retrieval, combine, generate |
| `graph.py` | Builds the LangGraph workflow connecting all nodes |
| `main.py` | Command-line entry point to run the pipeline |
| `test_web_search_rag.py` | Pytest tests (run without API keys) |
