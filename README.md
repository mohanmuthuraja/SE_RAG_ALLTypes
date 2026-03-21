# RAG Complete Guide

A beginner-friendly, hands-on guide to **5 RAG (Retrieval Augmented Generation) methods** — from simple to advanced. Clone, configure, and run.

## What is RAG?

RAG enhances LLM responses by retrieving relevant information from external documents before generating an answer. Instead of relying only on training data, the model gets fresh, relevant context.

## The 5 Methods

```
Level 1: Simple RAG          → Basic retrieve-and-generate
Level 2: Corrective RAG      → Checks document relevance, falls back to web search
Level 3: Web Search RAG      → Combines web search with local knowledge
Level 4: Self RAG            → Self-reflects on answer quality, retries if needed
Level 5: Adaptive RAG        → Routes queries to the best strategy automatically
```

| Method | Complexity | Use Case |
|--------|-----------|----------|
| **Simple RAG** | ⭐ | Known topics, internal docs |
| **Corrective RAG** | ⭐⭐ | When retrieval quality varies |
| **Web Search RAG** | ⭐⭐ | Current events, broad topics |
| **Self RAG** | ⭐⭐⭐ | High-accuracy requirements |
| **Adaptive RAG** | ⭐⭐⭐⭐ | Production systems, diverse queries |

## Quick Start

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd "RAG Complete Guide"
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key (required)
# Optionally add Tavily API key for web search
```

### 3. Run Any Method

```bash
# Simple RAG
python 1_simple_rag/main.py "What is a neural network?"

# Corrective RAG
python 2_corrective_rag/main.py "How do transformers work?"

# Web Search RAG
python 3_web_search_rag/main.py "What are the latest AI trends?"

# Self RAG
python 4_self_rag/main.py "Explain the carbon cycle"

# Adaptive RAG
python 5_adaptive_rag/main.py "What is Python's asyncio?"
```

Each method also supports interactive mode — just run without arguments:
```bash
python 1_simple_rag/main.py
```

## Project Structure

```
RAG Complete Guide/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
│
├── shared/                    # Shared utilities (all methods use these)
│   ├── config.py              # Environment variables & settings
│   ├── llm.py                 # LLM wrapper (ChatOpenAI)
│   ├── embeddings.py          # Embeddings wrapper (OpenAIEmbeddings)
│   ├── vector_store.py        # ChromaDB vector store helpers
│   ├── document_loader.py     # Load & split text documents
│   ├── prompts.py             # All prompt templates
│   └── web_search.py          # Web search (Tavily / DuckDuckGo)
│
├── sample_data/               # Sample documents for the knowledge base
│   ├── ai_concepts.txt
│   ├── python_tips.txt
│   └── climate_change.txt
│
├── 1_simple_rag/              # Method 1: Basic RAG
├── 2_corrective_rag/          # Method 2: CRAG with relevance checking
├── 3_web_search_rag/          # Method 3: Web-augmented RAG
├── 4_self_rag/                # Method 4: Self-reflective RAG
├── 5_adaptive_rag/            # Method 5: Adaptive routing RAG
│
└── tests/                     # Shared test fixtures
    ├── conftest.py
    └── test_shared.py
```

Each method folder contains:
- `README.md` — What it does, flow diagram, how to run
- `main.py` — Standalone entry point
- `chain.py` or `graph.py` — Core logic
- `nodes.py` + `state.py` — Graph nodes and state (for LangGraph methods)
- `test_*.py` — Unit tests

## Prerequisites

- Python 3.10+
- OpenAI API key ([get one here](https://platform.openai.com/api-keys))
- Optional: Tavily API key for web search ([free tier](https://tavily.com))

## Tech Stack

- **LangChain** — LLM framework
- **LangGraph** — Graph-based workflows (methods 2-5)
- **ChromaDB** — Vector database
- **OpenAI** — LLM and embeddings
- **Tavily/DuckDuckGo** — Web search

## Running Tests

```bash
# Run all tests
pytest

# Run tests for a specific method
pytest 1_simple_rag/test_simple_rag.py
pytest 2_corrective_rag/test_corrective_rag.py

# Run shared utility tests
pytest tests/test_shared.py

# Verbose output
pytest -v
```

## Learning Path

Start with **Simple RAG** to understand the basics, then progress through each method:

1. **Simple RAG** — Learn retrieval + generation
2. **Corrective RAG** — Learn document quality checking
3. **Web Search RAG** — Learn external data integration
4. **Self RAG** — Learn self-reflection and retry loops
5. **Adaptive RAG** — See how everything comes together

Each method's README explains the concepts and architecture.

## License

MIT
