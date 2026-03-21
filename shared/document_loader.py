"""
Document Loader module.

Loads text files and splits them into smaller chunks for the vector store.
Why chunks? LLMs have limited context, and smaller chunks = more precise retrieval.
Overlap ensures we don't cut important information at chunk boundaries.
"""

import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from shared.config import SAMPLE_DATA_DIR


def load_sample_documents(data_dir: str = None):
    """
    Load all .txt files from the sample_data directory.

    Args:
        data_dir: Directory containing text files (default: sample_data/)

    Returns:
        List of LangChain Document objects
    """
    data_dir = data_dir or SAMPLE_DATA_DIR
    documents = []

    for filename in sorted(os.listdir(data_dir)):
        if filename.endswith(".txt"):
            filepath = os.path.join(data_dir, filename)
            loader = TextLoader(filepath, encoding="utf-8")
            documents.extend(loader.load())

    return documents


def split_documents(documents, chunk_size: int = 500, chunk_overlap: int = 50):
    """
    Split documents into smaller chunks.

    Args:
        documents: List of LangChain Document objects
        chunk_size: Maximum characters per chunk (default: 500)
        chunk_overlap: Overlap between chunks to preserve context (default: 50)

    Returns:
        List of smaller Document chunks
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)


def load_and_split(data_dir: str = None, chunk_size: int = 500, chunk_overlap: int = 50):
    """
    Load sample documents and split them into chunks. Convenience function.

    Returns:
        List of Document chunks ready for the vector store
    """
    docs = load_sample_documents(data_dir)
    return split_documents(docs, chunk_size, chunk_overlap)
