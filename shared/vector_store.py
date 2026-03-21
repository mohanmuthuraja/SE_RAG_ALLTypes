"""
Vector Store module using ChromaDB.

A vector store is like a smart database that stores text as numerical vectors.
When you search, it finds the most similar vectors (= most relevant text chunks).
"""

from langchain_chroma import Chroma
from shared.embeddings import get_embeddings


def create_vector_store(documents, collection_name="rag_collection", persist_directory=None):
    """
    Create a new ChromaDB vector store from documents.

    Args:
        documents: List of LangChain Document objects
        collection_name: Name for the collection
        persist_directory: If set, saves to disk; otherwise in-memory

    Returns:
        Chroma vector store instance
    """
    embeddings = get_embeddings()

    kwargs = {
        "documents": documents,
        "embedding": embeddings,
        "collection_name": collection_name,
    }
    if persist_directory:
        kwargs["persist_directory"] = persist_directory

    return Chroma.from_documents(**kwargs)


def load_vector_store(collection_name="rag_collection", persist_directory="./chroma_db"):
    """
    Load an existing ChromaDB vector store from disk.

    Args:
        collection_name: Name of the collection to load
        persist_directory: Directory where the DB is saved

    Returns:
        Chroma vector store instance
    """
    embeddings = get_embeddings()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )


def get_retriever(vector_store, k: int = 4):
    """
    Get a retriever from a vector store.

    Args:
        vector_store: Chroma vector store instance
        k: Number of documents to retrieve (default: 4)

    Returns:
        A retriever that finds the k most relevant documents
    """
    return vector_store.as_retriever(search_kwargs={"k": k})
