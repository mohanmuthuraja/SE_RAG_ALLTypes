# 1. Simple RAG

**Simple RAG** is the most basic form of Retrieval-Augmented Generation. It takes a user's question, searches a document store for the most relevant text chunks, and passes them to an LLM to generate an answer. There are no feedback loops, no quality checks -- just a straightforward retrieve-and-generate pipeline. This is the foundation that every other RAG method builds on.

## How It Works

```
  +----------+       +-----------+       +----------+       +--------+
  | Question | ----> | Retrieve  | ----> | Generate | ----> | Answer |
  |          |       | (top-k    |       | (LLM +   |       |        |
  |          |       |  chunks)  |       |  context) |       |        |
  +----------+       +-----------+       +----------+       +--------+

  Step 1: User asks     Step 2: ChromaDB      Step 3: LLM reads    Step 4: User
  a question            finds the 4 most      the chunks and       gets a concise
                        relevant chunks       writes an answer     answer
```

## How to Run

Make sure you have set your OpenAI API key:

```bash
export OPENAI_API_KEY="sk-..."
```

Then run from this directory:

```bash
# Single question
python main.py "What is machine learning?"

# Interactive mode (keeps asking for questions)
python main.py
```

## Example Output

```
Loading and splitting documents...
  Created 12 chunks from sample documents.
Creating vector store...
Simple RAG chain is ready!

============================================================
Question: What is machine learning?
============================================================

--- Retrieved Documents ---
  [1] (ai_concepts.txt) Machine learning is a subset of artificial intelligence...
  [2] (ai_concepts.txt) Supervised learning uses labeled training data to learn...
  [3] (python_basics.txt) Python is widely used in machine learning due to...
  [4] (ai_concepts.txt) Deep learning is a type of machine learning that uses...

--- Answer ---
Machine learning is a subset of artificial intelligence that enables
computers to learn from data without being explicitly programmed.
It uses algorithms to identify patterns in data and make predictions
or decisions based on those patterns.
```

## When to Use Simple RAG

| Scenario | Use Simple RAG? |
|---|---|
| Quick prototyping and demos | Yes |
| Documents are high quality and well-organized | Yes |
| You need the fastest, cheapest option | Yes |
| Answers must be verified for accuracy | No -- use Self RAG |
| Retrieved docs might be irrelevant | No -- use Corrective RAG |
| Questions span multiple topics or need web search | No -- use Adaptive RAG |

## Files in This Directory

| File | Purpose |
|---|---|
| `chain.py` | Builds the RAG chain using shared modules |
| `main.py` | CLI entry point (single question or interactive) |
| `test_simple_rag.py` | Unit tests (run with `pytest`) |
