"""
Tests for Corrective RAG.

These tests verify the core logic of the CRAG pipeline without
requiring API keys or external services. We use unittest.mock to
replace LLM calls and web searches with predictable fake responses.

Run with:
    pytest test_corrective_rag.py -v
"""

import sys
import os

# Add paths so imports work when running tests directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
from unittest.mock import patch, MagicMock
from state import GraphState
from nodes import decide_to_generate


# ---------------------------------------------------------------------------
# Test 1: State creation
# ---------------------------------------------------------------------------
class TestGraphState:
    """Test that the GraphState TypedDict works correctly."""

    def test_create_empty_state(self):
        state: GraphState = {
            "question": "What is AI?",
            "generation": "",
            "documents": [],
            "web_search_needed": "no",
        }
        assert state["question"] == "What is AI?"
        assert state["generation"] == ""
        assert state["documents"] == []
        assert state["web_search_needed"] == "no"

    def test_create_state_with_documents(self):
        state: GraphState = {
            "question": "Explain RAG",
            "generation": "RAG stands for...",
            "documents": ["doc1 content", "doc2 content", "doc3 content"],
            "web_search_needed": "yes",
        }
        assert len(state["documents"]) == 3
        assert state["web_search_needed"] == "yes"

    def test_state_is_a_dict(self):
        state: GraphState = {
            "question": "test",
            "generation": "",
            "documents": [],
            "web_search_needed": "no",
        }
        assert isinstance(state, dict)


# ---------------------------------------------------------------------------
# Test 2: Routing logic (decide_to_generate)
# ---------------------------------------------------------------------------
class TestDecideToGenerate:
    """Test the conditional routing function."""

    def test_routes_to_generate_when_docs_relevant(self):
        state = {"question": "What is AI?", "documents": ["relevant doc"], "web_search_needed": "no"}
        assert decide_to_generate(state) == "generate"

    def test_routes_to_web_search_when_docs_irrelevant(self):
        state = {"question": "What is AI?", "documents": [], "web_search_needed": "yes"}
        assert decide_to_generate(state) == "web_search"

    def test_defaults_to_generate_when_flag_missing(self):
        state = {"question": "What is AI?", "documents": ["some doc"]}
        assert decide_to_generate(state) == "generate"

    def test_routes_to_generate_with_explicit_no(self):
        state = {"web_search_needed": "no"}
        assert decide_to_generate(state) == "generate"


# ---------------------------------------------------------------------------
# Test 3: Node functions with mocked LLM
# ---------------------------------------------------------------------------
class TestNodesWithMockedLLM:
    """Test node functions by mocking external dependencies."""

    @patch("nodes._vector_store")
    @patch("nodes.setup_vector_store")
    def test_retrieve_returns_documents(self, mock_setup, mock_vs):
        from nodes import retrieve

        mock_doc1 = MagicMock()
        mock_doc1.page_content = "AI is artificial intelligence."
        mock_doc2 = MagicMock()
        mock_doc2.page_content = "Machine learning is a subset of AI."

        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = [mock_doc1, mock_doc2]
        mock_vs_instance = MagicMock()
        mock_vs_instance.as_retriever.return_value = mock_retriever
        mock_setup.return_value = mock_vs_instance

        state = {"question": "What is AI?"}
        result = retrieve(state)

        assert len(result["documents"]) == 2
        assert "artificial intelligence" in result["documents"][0]

    @patch("nodes.get_llm")
    def test_grade_documents_keeps_relevant(self, mock_get_llm):
        """grade_documents() should keep docs graded as relevant."""
        from nodes import grade_documents

        # The node does: RELEVANCE_GRADER_PROMPT | llm, then calls .invoke()
        # PROMPT | llm calls prompt.__or__(llm) which returns a RunnableSequence
        # We need to mock the llm so that when the prompt pipes into it, the
        # resulting chain's invoke returns our mock response.
        mock_response = MagicMock()
        mock_response.content = "yes"

        # Create an LLM mock where any pipe chain returns a chain that returns our response
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = mock_response
        # When PROMPT | llm is called, LangChain creates a RunnableSequence
        # We patch get_llm to return a mock that, when used in a chain, returns our response
        mock_get_llm.return_value = mock_llm

        # Patch the entire chain by mocking RELEVANCE_GRADER_PROMPT.__or__
        with patch("nodes.RELEVANCE_GRADER_PROMPT") as mock_prompt:
            mock_chain = MagicMock()
            mock_chain.invoke.return_value = mock_response
            mock_prompt.__or__ = MagicMock(return_value=mock_chain)

            state = {
                "question": "What is AI?",
                "documents": ["doc about AI", "another doc about AI"],
            }
            result = grade_documents(state)

            assert len(result["documents"]) == 2
            assert result["web_search_needed"] == "no"

    @patch("nodes.get_llm")
    def test_grade_documents_filters_irrelevant(self, mock_get_llm):
        """grade_documents() should filter out irrelevant docs and flag web search."""
        from nodes import grade_documents

        mock_response = MagicMock()
        mock_response.content = "no"
        mock_llm = MagicMock()
        mock_get_llm.return_value = mock_llm

        with patch("nodes.RELEVANCE_GRADER_PROMPT") as mock_prompt:
            mock_chain = MagicMock()
            mock_chain.invoke.return_value = mock_response
            mock_prompt.__or__ = MagicMock(return_value=mock_chain)

            state = {
                "question": "What is quantum computing?",
                "documents": ["doc about cooking", "doc about sports"],
            }
            result = grade_documents(state)

            assert len(result["documents"]) == 0
            assert result["web_search_needed"] == "yes"

    @patch("nodes.get_llm")
    def test_transform_query_rewrites_question(self, mock_get_llm):
        """transform_query() should return a rewritten question."""
        from nodes import transform_query

        mock_response = MagicMock()
        mock_response.content = "What are the fundamentals of artificial intelligence?"
        mock_llm = MagicMock()
        mock_get_llm.return_value = mock_llm

        with patch("nodes.QUERY_REWRITER_PROMPT") as mock_prompt:
            mock_chain = MagicMock()
            mock_chain.invoke.return_value = mock_response
            mock_prompt.__or__ = MagicMock(return_value=mock_chain)

            state = {"question": "What is AI?"}
            result = transform_query(state)

            assert result["question"] == "What are the fundamentals of artificial intelligence?"

    @patch("nodes.web_search")
    def test_web_search_node_appends_results(self, mock_web_search):
        from nodes import web_search_node

        mock_doc = MagicMock()
        mock_doc.page_content = "Web result about AI."
        mock_web_search.return_value = [mock_doc]

        state = {"question": "What is AI?", "documents": ["existing doc"]}
        result = web_search_node(state)

        assert len(result["documents"]) == 2
        assert "Web result about AI." in result["documents"]

    @patch("nodes.get_llm")
    def test_generate_produces_answer(self, mock_get_llm):
        """generate() should produce an answer from documents."""
        from nodes import generate

        mock_response = MagicMock()
        mock_response.content = "AI is the simulation of human intelligence by machines."
        mock_llm = MagicMock()
        mock_get_llm.return_value = mock_llm

        with patch("nodes.RAG_PROMPT") as mock_prompt:
            mock_chain = MagicMock()
            mock_chain.invoke.return_value = mock_response
            mock_prompt.__or__ = MagicMock(return_value=mock_chain)

            state = {
                "question": "What is AI?",
                "documents": ["AI stands for artificial intelligence."],
            }
            result = generate(state)

            assert "generation" in result
            assert result["generation"] == "AI is the simulation of human intelligence by machines."
