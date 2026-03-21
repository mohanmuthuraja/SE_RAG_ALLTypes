"""
Tests for Simple RAG.

These tests verify the chain logic WITHOUT requiring real API keys.
We mock the OpenAI calls so tests run fast and free.

Run with:
    pytest test_simple_rag.py -v
"""

import os
import sys
from unittest.mock import patch, MagicMock

import pytest

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Test: format_docs
# ---------------------------------------------------------------------------

class TestFormatDocs:
    """Tests for the format_docs helper function."""

    def test_format_single_doc(self):
        """A single document should return its page_content as-is."""
        from chain import format_docs

        docs = [Document(page_content="Hello world")]
        result = format_docs(docs)
        assert result == "Hello world"

    def test_format_multiple_docs(self):
        """Multiple documents should be joined with double newlines."""
        from chain import format_docs

        docs = [
            Document(page_content="First chunk"),
            Document(page_content="Second chunk"),
            Document(page_content="Third chunk"),
        ]
        result = format_docs(docs)
        assert result == "First chunk\n\nSecond chunk\n\nThird chunk"

    def test_format_empty_list(self):
        """An empty list should return an empty string."""
        from chain import format_docs

        result = format_docs([])
        assert result == ""


# ---------------------------------------------------------------------------
# Test: build_rag_chain
# ---------------------------------------------------------------------------

class TestBuildRagChain:
    """Tests that the RAG chain builds correctly with mocked dependencies."""

    @patch("chain.get_llm")
    @patch("chain.get_retriever")
    @patch("chain.create_vector_store")
    @patch("chain.load_and_split")
    def test_chain_builds_without_error(
        self, mock_load, mock_vector_store, mock_get_retriever, mock_llm
    ):
        """
        The chain should build successfully when we mock out external calls.
        This verifies the wiring is correct without needing API keys.
        """
        from chain import build_rag_chain

        # Mock load_and_split to return some fake document chunks
        mock_load.return_value = [
            Document(page_content="AI is artificial intelligence."),
            Document(page_content="Python is a programming language."),
        ]

        # Mock the vector store and retriever
        mock_store = MagicMock()
        mock_vector_store.return_value = mock_store
        mock_retriever = MagicMock()
        mock_get_retriever.return_value = mock_retriever

        # Mock the LLM
        mock_llm.return_value = MagicMock()

        # Build the chain - this should not raise any errors
        chain, retriever = build_rag_chain()

        # Verify the shared modules were called correctly
        mock_load.assert_called_once()
        mock_vector_store.assert_called_once()
        assert retriever is mock_retriever
        assert chain is not None

    @patch("chain.get_llm")
    @patch("chain.get_retriever")
    @patch("chain.create_vector_store")
    @patch("chain.load_and_split")
    def test_chain_uses_correct_collection_name(
        self, mock_load, mock_vector_store, mock_get_retriever, mock_llm
    ):
        """The vector store should be created with the 'simple_rag' collection."""
        from chain import build_rag_chain

        mock_load.return_value = [Document(page_content="test")]
        mock_vector_store.return_value = MagicMock()
        mock_get_retriever.return_value = MagicMock()
        mock_llm.return_value = MagicMock()

        build_rag_chain()

        # Check that create_vector_store was called with collection_name="simple_rag"
        call_kwargs = mock_vector_store.call_args
        assert call_kwargs[1].get("collection_name") == "simple_rag" or \
               (len(call_kwargs[0]) > 1 and call_kwargs[0][1] == "simple_rag")

    @patch("chain.get_llm")
    @patch("chain.get_retriever")
    @patch("chain.create_vector_store")
    @patch("chain.load_and_split")
    def test_retriever_uses_k_equals_4(
        self, mock_load, mock_vector_store, mock_get_retriever, mock_llm
    ):
        """The retriever should be configured to return 4 documents."""
        from chain import build_rag_chain

        mock_load.return_value = [Document(page_content="test")]
        mock_store = MagicMock()
        mock_vector_store.return_value = mock_store
        mock_get_retriever.return_value = MagicMock()
        mock_llm.return_value = MagicMock()

        build_rag_chain()

        # get_retriever is called with (vector_store, k=4)
        mock_get_retriever.assert_called_once_with(mock_store, k=4)


# ---------------------------------------------------------------------------
# Test: run_query
# ---------------------------------------------------------------------------

class TestRunQuery:
    """Tests for the run_query function."""

    @patch("main.build_rag_chain")
    def test_run_query_returns_expected_keys(self, mock_build):
        """run_query should return a dict with question, answer, and source_docs."""
        # We need to import main after patching
        from main import run_query

        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "AI stands for Artificial Intelligence."

        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = [
            Document(page_content="AI is artificial intelligence.")
        ]

        result = run_query(
            "What is AI?",
            chain=mock_chain,
            retriever=mock_retriever,
        )

        assert "question" in result
        assert "answer" in result
        assert "source_docs" in result
        assert result["question"] == "What is AI?"
        assert result["answer"] == "AI stands for Artificial Intelligence."
        assert len(result["source_docs"]) == 1
