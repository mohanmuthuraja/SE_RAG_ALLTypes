"""
Embeddings wrapper.

Embeddings convert text into numerical vectors (lists of numbers).
Similar texts will have similar vectors, which is how RAG finds relevant documents.
"""

from langchain_openai import OpenAIEmbeddings
from shared.config import EMBEDDING_MODEL, OPENAI_API_KEY


def get_embeddings(model: str = None):
    """
    Get a configured OpenAIEmbeddings instance.

    Args:
        model: Embedding model name (default: text-embedding-3-small from config)

    Returns:
        OpenAIEmbeddings instance
    """
    return OpenAIEmbeddings(
        model=model or EMBEDDING_MODEL,
        api_key=OPENAI_API_KEY,
    )
