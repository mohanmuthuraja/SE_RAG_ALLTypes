"""
Tests for Adaptive RAG.

These tests verify the routing logic, decision functions, and all three
query paths (vectorstore, web_search, direct) WITHOUT calling real LLMs
or web APIs.  We mock everything so the tests run fast and free.

Run with:
    cd 5_adaptive_rag
    python -m pytest test_adaptive_rag.py -v
"""

import os
import sys
from unittest.mock import patch, MagicMock

import pytest

# ---------------------------------------------------------------------------
# Path setup (same trick as main.py)
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nodes import (
    route_datasource,
    route_after_grading,
    decide_after_generation,
    route_query,
    retrieve,
    web_search_node,
    grade_documents,
    generate,
    direct_answer,
    grade_hallucination,
    grade_answer,
    transform_query,
    MAX_RETRIES,
)


# ===================================================================
# Tests for routing functions (pure logic, no mocks needed)
# ===================================================================


class TestRouteDatasource:
    """Test the route_datasource routing function."""

    def test_routes_to_vectorstore(self):
        state = {"datasource": "vectorstore"}
        assert route_datasource(state) == "vectorstore"

    def test_routes_to_web_search(self):
        state = {"datasource": "web_search"}
        assert route_datasource(state) == "web_search"

    def test_routes_to_direct(self):
        state = {"datasource": "direct"}
        assert route_datasource(state) == "direct"

    def test_defaults_to_vectorstore_when_missing(self):
        state = {}
        assert route_datasource(state) == "vectorstore"


class TestRouteAfterGrading:
    """Test the route_after_grading routing function."""

    def test_generate_when_docs_relevant(self):
        state = {"web_search_needed": "no"}
        assert route_after_grading(state) == "generate"

    def test_web_search_when_docs_not_relevant(self):
        state = {"web_search_needed": "yes"}
        assert route_after_grading(state) == "web_search"


class TestDecideAfterGeneration:
    """Test the decide_after_generation routing function."""

    def test_end_when_answer_is_good(self):
        state = {"web_search_needed": "no", "retry_count": 0}
        assert decide_after_generation(state) == "end"

    def test_retry_when_answer_is_bad(self):
        state = {"web_search_needed": "yes", "retry_count": 0}
        assert decide_after_generation(state) == "retry"

    def test_end_when_max_retries_reached(self):
        state = {"web_search_needed": "yes", "retry_count": MAX_RETRIES}
        assert decide_after_generation(state) == "end"

    def test_retry_just_below_max(self):
        state = {"web_search_needed": "yes", "retry_count": MAX_RETRIES - 1}
        assert decide_after_generation(state) == "retry"


# ===================================================================
# Helper: mock a prompt-pipe-llm chain (PROMPT | llm)
# ===================================================================

def _patch_prompt_chain(prompt_path, response_content):
    """
    Return a patch context manager that mocks a PROMPT | llm chain.

    The nodes do: chain = PROMPT | llm; result = chain.invoke(...)
    We mock the PROMPT so that PROMPT.__or__(llm) returns a mock chain
    whose .invoke() returns a mock response with .content = response_content.
    """
    mock_response = MagicMock()
    mock_response.content = response_content
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = mock_response
    return patch(prompt_path, **{"__or__": MagicMock(return_value=mock_chain)})


# ===================================================================
# Tests for node functions (mock LLM and external calls)
# ===================================================================


class TestRouteQuery:
    """Test the route_query node with mocked LLM."""

    @patch("nodes.get_llm")
    def test_routes_to_vectorstore(self, mock_get_llm):
        with _patch_prompt_chain("nodes.ROUTER_PROMPT", "vectorstore"):
            state = {"question": "What is machine learning?"}
            result = route_query(state)
            assert result["datasource"] == "vectorstore"

    @patch("nodes.get_llm")
    def test_routes_to_web_search(self, mock_get_llm):
        with _patch_prompt_chain("nodes.ROUTER_PROMPT", "web_search"):
            state = {"question": "What happened in the news today?"}
            result = route_query(state)
            assert result["datasource"] == "web_search"

    @patch("nodes.get_llm")
    def test_routes_to_direct(self, mock_get_llm):
        with _patch_prompt_chain("nodes.ROUTER_PROMPT", "direct"):
            state = {"question": "Hello!"}
            result = route_query(state)
            assert result["datasource"] == "direct"

    @patch("nodes.get_llm")
    def test_defaults_on_unexpected_value(self, mock_get_llm):
        with _patch_prompt_chain("nodes.ROUTER_PROMPT", "something_weird"):
            state = {"question": "test"}
            result = route_query(state)
            assert result["datasource"] == "vectorstore"


class TestDirectAnswer:
    """Test the direct_answer node."""

    @patch("nodes.get_llm")
    def test_returns_generation(self, mock_get_llm):
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Hello! I'm doing well."
        mock_llm.invoke.return_value = mock_response
        mock_get_llm.return_value = mock_llm

        state = {"question": "Hello, how are you?"}
        result = direct_answer(state)

        assert result["generation"] == "Hello! I'm doing well."
        assert result["documents"] == []


class TestWebSearchNode:
    """Test the web_search_node with mocked web search."""

    @patch("nodes.web_search")
    def test_returns_web_documents(self, mock_web_search):
        mock_doc = MagicMock()
        mock_doc.page_content = "Web result about AI"
        mock_web_search.return_value = [mock_doc]

        state = {"question": "Latest AI news", "documents": []}
        result = web_search_node(state)

        assert "Web result about AI" in result["documents"]

    @patch("nodes.web_search")
    def test_appends_to_existing_documents(self, mock_web_search):
        mock_doc = MagicMock()
        mock_doc.page_content = "New web result"
        mock_web_search.return_value = [mock_doc]

        state = {"question": "test", "documents": ["existing doc"]}
        result = web_search_node(state)

        assert "existing doc" in result["documents"]
        assert "New web result" in result["documents"]


class TestGradeDocuments:
    """Test document grading with mocked LLM."""

    @patch("nodes.get_llm")
    def test_keeps_relevant_documents(self, mock_get_llm):
        with _patch_prompt_chain("nodes.RELEVANCE_GRADER_PROMPT", "yes"):
            state = {
                "question": "What is AI?",
                "documents": ["AI is artificial intelligence.", "Machine learning is a subset of AI."],
            }
            result = grade_documents(state)
            assert len(result["documents"]) == 2
            assert result["web_search_needed"] == "no"

    @patch("nodes.get_llm")
    def test_filters_irrelevant_documents(self, mock_get_llm):
        with _patch_prompt_chain("nodes.RELEVANCE_GRADER_PROMPT", "no"):
            state = {
                "question": "What is AI?",
                "documents": ["Recipe for chocolate cake."],
            }
            result = grade_documents(state)
            assert len(result["documents"]) == 0
            assert result["web_search_needed"] == "yes"


class TestGenerate:
    """Test the generate node."""

    @patch("nodes.get_llm")
    def test_generates_answer(self, mock_get_llm):
        with _patch_prompt_chain("nodes.RAG_PROMPT", "AI stands for Artificial Intelligence."):
            state = {
                "question": "What is AI?",
                "documents": ["AI is a branch of computer science."],
            }
            result = generate(state)
            assert result["generation"] == "AI stands for Artificial Intelligence."


class TestTransformQuery:
    """Test query transformation."""

    @patch("nodes.get_llm")
    def test_rewrites_question(self, mock_get_llm):
        with _patch_prompt_chain("nodes.QUERY_REWRITER_PROMPT", "What are the key concepts of machine learning?"):
            state = {"question": "ML stuff", "retry_count": 0}
            result = transform_query(state)
            assert result["question"] == "What are the key concepts of machine learning?"
            assert result["retry_count"] == 1

    @patch("nodes.get_llm")
    def test_increments_retry_count(self, mock_get_llm):
        with _patch_prompt_chain("nodes.QUERY_REWRITER_PROMPT", "improved question"):
            state = {"question": "test", "retry_count": 2}
            result = transform_query(state)
            assert result["retry_count"] == 3


class TestGradeHallucination:
    """Test hallucination grading."""

    @patch("nodes.get_llm")
    def test_grounded_answer(self, mock_get_llm):
        with _patch_prompt_chain("nodes.HALLUCINATION_GRADER_PROMPT", "yes"):
            state = {
                "documents": ["AI is artificial intelligence."],
                "generation": "AI stands for artificial intelligence.",
            }
            result = grade_hallucination(state)
            assert result["web_search_needed"] == "no"

    @patch("nodes.get_llm")
    def test_hallucinated_answer(self, mock_get_llm):
        with _patch_prompt_chain("nodes.HALLUCINATION_GRADER_PROMPT", "no"):
            state = {
                "documents": ["AI is artificial intelligence."],
                "generation": "AI was invented in 1842 by Ada Lovelace.",
            }
            result = grade_hallucination(state)
            assert result["web_search_needed"] == "yes"


class TestGradeAnswer:
    """Test answer quality grading."""

    @patch("nodes.get_llm")
    def test_useful_answer(self, mock_get_llm):
        with _patch_prompt_chain("nodes.ANSWER_GRADER_PROMPT", "yes"):
            state = {
                "question": "What is AI?",
                "generation": "AI is a field of computer science.",
            }
            result = grade_answer(state)
            assert result["web_search_needed"] == "no"

    @patch("nodes.get_llm")
    def test_useless_answer(self, mock_get_llm):
        with _patch_prompt_chain("nodes.ANSWER_GRADER_PROMPT", "no"):
            state = {
                "question": "What is AI?",
                "generation": "The weather is nice today.",
            }
            result = grade_answer(state)
            assert result["web_search_needed"] == "yes"
