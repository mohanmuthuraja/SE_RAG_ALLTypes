"""
Prompt Templates for all RAG methods.

These prompts are the "instructions" we give to the LLM at each step.
Good prompts = good results. Each prompt is designed for a specific task.
"""

from langchain_core.prompts import ChatPromptTemplate

# --- RAG Generation Prompt ---
# Used by all methods to generate the final answer
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant for question-answering tasks.
Use the following retrieved context to answer the question.
If you don't know the answer from the context, say "I don't have enough information to answer this question."
Keep your answer concise and accurate (3-5 sentences)."""),
    ("human", """Context:
{context}

Question: {question}

Answer:"""),
])

# --- Document Relevance Grader ---
# Used by Corrective RAG, Self RAG, and Adaptive RAG
RELEVANCE_GRADER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a grader assessing the relevance of a retrieved document to a user question.
If the document contains keywords or meaning related to the question, grade it as relevant.
Give a binary score 'yes' or 'no' to indicate whether the document is relevant."""),
    ("human", """Retrieved document:
{document}

User question: {question}

Is this document relevant to the question? (yes/no):"""),
])

# --- Hallucination Grader ---
# Used by Self RAG and Adaptive RAG
HALLUCINATION_GRADER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a grader assessing whether an LLM generation is grounded in a set of retrieved documents.
Give a binary score 'yes' or 'no'. 'yes' means the generation is grounded in the documents."""),
    ("human", """Documents:
{documents}

LLM Generation: {generation}

Is this generation grounded in the documents? (yes/no):"""),
])

# --- Answer Quality Grader ---
# Used by Self RAG and Adaptive RAG
ANSWER_GRADER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a grader assessing whether an answer addresses the user's question.
Give a binary score 'yes' or 'no'. 'yes' means the answer is useful and addresses the question."""),
    ("human", """User question: {question}

LLM Answer: {generation}

Does this answer address the question? (yes/no):"""),
])

# --- Query Rewriter ---
# Used when documents are not relevant or answers are poor
QUERY_REWRITER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a question re-writer that improves a question for better document retrieval.
Look at the original question and try to create a better version that will find more relevant documents.
Do not answer the question, just rewrite it."""),
    ("human", """Original question: {question}

Improved question:"""),
])

# --- Query Router ---
# Used by Adaptive RAG to decide the best retrieval strategy
ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert at routing user questions to the right data source.

You have three options:
- "vectorstore": For questions about topics in our knowledge base (AI concepts, Python programming, climate change)
- "web_search": For questions about current events, recent news, or topics NOT in our knowledge base
- "direct": For simple greetings, math, or questions that don't need external information

Return ONLY one word: vectorstore, web_search, or direct"""),
    ("human", """Question: {question}

Route to:"""),
])
