"""
Tests for Web Search RAG.

These tests verify the graph logic WITHOUT requiring API keys.
We mock the web search and LLM calls so tests run locally and fast.

Run with:
    pytest 3_web_search_rag/test_web_search_rag.py -v
"""

import sys
import os
from unittest.mock import patch, MagicMock

import pytest

# Fix imports so shared/ and local modules resolve
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from state import GraphState
from nodes import combine_sources


# ---------------------------------------------------------------------------
# Test 1: combine_sources correctly merges and deduplicates
# ---------------------------------------------------------------------------
class TestCombineSources:
    """Tests for the combine_sources node."""

    def test_merges_web_and_vector_results(self):
        """Both web results and vector store docs should appear in output."""
        state = {
            "question": "What is AI?",
            "search_results": ["Web result about AI"],
            "documents": ["Local doc about AI"],
        }
        result = combine_sources(state)

        # Both sources should be in the combined documents
        assert "Web result about AI" in result["documents"]
        assert "Local doc about AI" in result["documents"]
        assert len(result["documents"]) == 2

    def test_deduplicates_identical_texts(self):
        """Identical text from both sources should only appear once."""
        state = {
            "question": "What is AI?",
            "search_results": ["Same content about AI"],
            "documents": ["Same content about AI"],
        }
        result = combine_sources(state)

        # Should be deduplicated to just one entry
        assert len(result["documents"]) == 1
        assert result["documents"][0] == "Same content about AI"

    def test_handles_empty_web_results(self):
        """Should work fine when web search returns nothing."""
        state = {
            "question": "test",
            "search_results": [],
            "documents": ["Local doc"],
        }
        result = combine_sources(state)
        assert result["documents"] == ["Local doc"]

    def test_handles_empty_vector_results(self):
        """Should work fine when vector store returns nothing."""
        state = {
            "question": "test",
            "search_results": ["Web result"],
            "documents": [],
        }
        result = combine_sources(state)
        assert result["documents"] == ["Web result"]

    def test_handles_both_empty(self):
        """Should return empty list when both sources are empty."""
        state = {
            "question": "test",
            "search_results": [],
            "documents": [],
        }
        result = combine_sources(state)
        assert result["documents"] == []

    def test_handles_missing_keys(self):
        """Should handle state where keys are missing (uses defaults)."""
        state = {"question": "test"}
        result = combine_sources(state)
        assert result["documents"] == []

    def test_skips_whitespace_only_entries(self):
        """Blank or whitespace-only entries should be filtered out."""
        state = {
            "question": "test",
            "search_results": ["Real content", "   ", ""],
            "documents": ["More content"],
        }
        result = combine_sources(state)
        assert len(result["documents"]) == 2

    def test_preserves_order_web_first(self):
        """Web results should come before vector store docs."""
        state = {
            "question": "test",
            "search_results": ["Web A", "Web B"],
            "documents": ["Local C", "Local D"],
        }
        result = combine_sources(state)
        assert result["documents"] == ["Web A", "Web B", "Local C", "Local D"]


# ---------------------------------------------------------------------------
# Test 2: State flow -- verify the state TypedDict has expected keys
# ---------------------------------------------------------------------------
class TestStateFlow:
    """Tests that verify the graph state structure."""

    def test_state_has_required_keys(self):
        """GraphState should define the four expected fields."""
        # TypedDict annotations tell us what keys are expected
        annotations = GraphState.__annotations__
        assert "question" in annotations
        assert "generation" in annotations
        assert "search_results" in annotations
        assert "documents" in annotations

    def test_state_can_be_created(self):
        """We should be able to create a valid state dict."""
        state: GraphState = {
            "question": "What is RAG?",
            "generation": "",
            "search_results": [],
            "documents": [],
        }
        assert state["question"] == "What is RAG?"


# ---------------------------------------------------------------------------
# Test 3: web_search_node with mocked web search
# ---------------------------------------------------------------------------
class TestWebSearchNode:
    """Tests for the web_search_node with mocked external calls."""

    @patch("nodes.web_search")
    def test_web_search_node_stores_results(self, mock_search):
        """web_search_node should call web_search and store content strings."""
        from nodes import web_search_node

        # Create mock Document objects (like what web_search returns)
        mock_doc1 = MagicMock()
        mock_doc1.page_content = "AI is transforming the world"
        mock_doc2 = MagicMock()
        mock_doc2.page_content = "Machine learning is a subset of AI"
        mock_search.return_value = [mock_doc1, mock_doc2]

        state = {"question": "What is AI?"}
        result = web_search_node(state)

        # Should have called web_search with the question
        mock_search.assert_called_once_with("What is AI?", max_results=3)
        # Should return content strings (not Document objects)
        assert len(result["search_results"]) == 2
        assert result["search_results"][0] == "AI is transforming the world"

    @patch("nodes.web_search")
    def test_web_search_node_handles_empty(self, mock_search):
        """Should handle empty search results gracefully."""
        from nodes import web_search_node

        mock_search.return_value = []
        state = {"question": "obscure topic"}
        result = web_search_node(state)

        assert result["search_results"] == []


# ---------------------------------------------------------------------------
# Test 4: generate node with mocked LLM
# ---------------------------------------------------------------------------
class TestGenerateNode:
    """Tests for the generate node with mocked LLM."""

    @patch("nodes.get_llm")
    def test_generate_produces_answer(self, mock_get_llm):
        """generate should invoke the LLM and return a generation string."""
        from nodes import generate

        mock_response = MagicMock()
        mock_response.content = "AI stands for Artificial Intelligence."
        mock_llm = MagicMock()
        mock_get_llm.return_value = mock_llm

        with patch("nodes.RAG_PROMPT") as mock_prompt:
            mock_chain = MagicMock()
            mock_chain.invoke.return_value = mock_response
            mock_prompt.__or__ = MagicMock(return_value=mock_chain)

            state = {
                "question": "What is AI?",
                "documents": ["AI is artificial intelligence"],
            }
            result = generate(state)

            assert result["generation"] == "AI stands for Artificial Intelligence."

    @patch("nodes.get_llm")
    def test_generate_handles_empty_documents(self, mock_get_llm):
        """generate should work even with no documents (empty context)."""
        from nodes import generate

        mock_response = MagicMock()
        mock_response.content = "I don't have enough information."
        mock_llm = MagicMock()
        mock_get_llm.return_value = mock_llm

        with patch("nodes.RAG_PROMPT") as mock_prompt:
            mock_chain = MagicMock()
            mock_chain.invoke.return_value = mock_response
            mock_prompt.__or__ = MagicMock(return_value=mock_chain)

            state = {"question": "What is AI?", "documents": []}
            result = generate(state)

            assert "information" in result["generation"].lower()
