# Method 2: Corrective RAG (CRAG)

## What is Corrective RAG?

Corrective RAG (CRAG) is an improvement over simple RAG that adds a **self-correction step**. After retrieving documents, it checks whether they are actually relevant to the question. If some documents are not relevant, CRAG rewrites the query and falls back to web search to find better information.

This prevents the common problem where a RAG system generates a confident-sounding answer based on irrelevant documents.

**Key idea:** Don't blindly trust retrieved documents. Verify them first, and have a backup plan.

## How It Works

```
                         +------------------+
                         |   User Question  |
                         +--------+---------+
                                  |
                                  v
                         +------------------+
                         |    Retrieve      |
                         | (vector store)   |
                         +--------+---------+
                                  |
                                  v
                         +------------------+
                         | Grade Documents  |
                         | (relevant? y/n)  |
                         +--------+---------+
                                  |
                        +---------+---------+
                        |                   |
                  All relevant?       Some irrelevant?
                        |                   |
                        v                   v
                   +----------+    +------------------+
                   | Generate |    | Transform Query  |
                   |  Answer  |    | (rewrite question)|
                   +----+-----+    +--------+---------+
                        |                   |
                        v                   v
                      [END]        +------------------+
                                   |   Web Search     |
                                   +--------+---------+
                                            |
                                            v
                                     +----------+
                                     | Generate |
                                     |  Answer  |
                                     +----+-----+
                                          |
                                          v
                                        [END]
```

## Files

| File | Purpose |
|------|---------|
| `state.py` | Defines the shared state (GraphState) that flows through the graph |
| `nodes.py` | Node functions: retrieve, grade, rewrite, web search, generate |
| `graph.py` | Builds the LangGraph workflow connecting all nodes |
| `main.py` | Entry point to run CRAG from the command line |
| `test_corrective_rag.py` | Tests that run without API keys |

## How to Run

```bash
# Make sure you're in the project root and have your .env file set up
# (see the main README for setup instructions)

# Single question
python 2_corrective_rag/main.py "What is machine learning?"

# Interactive mode
python 2_corrective_rag/main.py

# Run tests (no API keys needed)
pytest 2_corrective_rag/test_corrective_rag.py -v
```

## When to Use CRAG

**Use Corrective RAG when:**
- Your knowledge base may not cover all possible questions
- You want to reduce hallucinations from irrelevant retrieved documents
- You have access to web search as a fallback
- Accuracy matters more than speed (CRAG adds extra LLM calls for grading)

**Compared to Simple RAG:**
- Simple RAG trusts all retrieved documents blindly
- CRAG verifies relevance and has a fallback, producing more reliable answers
- CRAG is slower due to the grading step but more accurate

**Compared to Self RAG (Method 3):**
- CRAG checks documents *before* generation
- Self RAG also checks the *answer* after generation for hallucinations
- Self RAG adds more verification but is even slower

## Dependencies

- `langgraph` - For building the stateful workflow graph
- `langchain-openai` - For the LLM and embeddings
- `langchain-chroma` - For the vector store
- `tavily-python` or `duckduckgo-search` - For web search fallback
