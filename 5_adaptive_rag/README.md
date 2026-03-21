# 5. Adaptive RAG - The Master Method

Adaptive RAG is the **most advanced** method in this guide. It acts as an
intelligent orchestrator that picks the best retrieval strategy for each
question, then validates and self-corrects the answer.

Think of it as the "boss" that delegates work to the right specialist:

- Knowledge-base questions go to the **vector store**
- Current-events questions go to **web search**
- Simple greetings or math go **directly to the LLM**

It then applies quality checks from Corrective RAG and Self-RAG to make
sure the answer is both grounded and useful.


## How It Builds On Previous Methods

| Method | What It Contributes |
|---|---|
| 1. Simple RAG | Basic retrieve-and-generate pipeline |
| 2. Corrective RAG | Document relevance grading, web search fallback |
| 3. Web Search RAG | Dedicated web search path |
| 4. Self RAG | Hallucination check, answer quality check, retry loop |
| **5. Adaptive RAG** | **Intelligent routing + all of the above** |


## Flow Diagram

```
                         START
                           |
                     route_query
                    (LLM classifies)
                     /    |     \
                    /     |      \
            vectorstore  web    direct
                  |     search     |
              retrieve    |    direct_answer
                  |       |        |
           grade_documents|       END
              /       \   |
         [relevant]  [not]|
             |         \  |
          generate  web_search_node
             |           |
             +-----------+
             |
        grade_hallucination
             |
        grade_answer
             |
     decide_after_generation
        /           \
     [end]        [retry]
       |             |
      END      transform_query
                     |
               web_search_node
                     |
                  generate  --> (loops back to grading)
```


## Files

| File | Purpose |
|---|---|
| `state.py` | GraphState TypedDict -- the shared memory for all nodes |
| `nodes.py` | All node functions (route, retrieve, generate, grade, etc.) |
| `graph.py` | LangGraph StateGraph wiring -- connects nodes with edges |
| `main.py` | CLI entry point -- run queries from the terminal |
| `test_adaptive_rag.py` | Pytest suite -- tests routing and all three paths |


## How to Run

```bash
# Make sure you are in the project root and have set up your .env file
# (see the top-level README for API key setup)

# Single question
cd 5_adaptive_rag
python main.py "What is machine learning?"

# The router will pick vectorstore for this one:
python main.py "Explain neural networks"

# The router will pick web search for this one:
python main.py "What happened in the news today?"

# The router will pick direct answer for this one:
python main.py "Hello, how are you?"

# Interactive mode (keep asking questions)
python main.py

# Run tests (no API keys needed -- everything is mocked)
python -m pytest test_adaptive_rag.py -v
```


## When to Use Adaptive RAG

**Best for:**
- Production systems that handle diverse query types
- Applications where you cannot predict what users will ask
- Systems that need high answer quality with self-correction

**Trade-offs:**
- More LLM calls per query (routing + grading + generation)
- Higher latency and cost than simpler methods
- More complex to debug (use the print statements to trace the flow)

**Start simple (Method 1), add complexity only when you need it.**
If all your queries are the same type, a simpler method may be better.
Adaptive RAG shines when queries are unpredictable and quality matters.
