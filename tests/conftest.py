"""
Shared test fixtures for all RAG methods.

These fixtures provide mock versions of LLMs, embeddings, and vector stores
so tests can run without API keys.
"""

import sys
import os
import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def sample_documents():
    """Create sample Document objects for testing."""
    return [
        Document(page_content="AI is the simulation of human intelligence.", metadata={"source": "ai.txt"}),
        Document(page_content="Python decorators modify function behavior.", metadata={"source": "python.txt"}),
        Document(page_content="Climate change is caused by greenhouse gases.", metadata={"source": "climate.txt"}),
        Document(page_content="Neural networks are inspired by the brain.", metadata={"source": "ai.txt"}),
        Document(page_content="Virtual environments isolate dependencies.", metadata={"source": "python.txt"}),
    ]


@pytest.fixture
def mock_llm_response():
    """Create a mock LLM that returns a fixed response."""
    mock = MagicMock()
    mock.invoke.return_value = MagicMock(content="This is a test answer.")
    return mock


@pytest.fixture
def mock_embeddings():
    """Create mock embeddings that return fixed vectors."""
    mock = MagicMock()
    mock.embed_documents.return_value = [[0.1] * 1536 for _ in range(5)]
    mock.embed_query.return_value = [0.1] * 1536
    return mock
