"""
Tests for the shared utility modules.
These tests verify that shared components work correctly.
"""

import sys
import os
import pytest
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestConfig:
    """Test configuration module."""

    def test_config_loads(self):
        from shared.config import get_config
        config = get_config()
        assert "llm_model" in config
        assert "embedding_model" in config
        assert "sample_data_dir" in config

    def test_default_model(self):
        from shared.config import LLM_MODEL
        assert LLM_MODEL == "gpt-4o-mini" or isinstance(LLM_MODEL, str)

    def test_sample_data_dir_exists(self):
        from shared.config import SAMPLE_DATA_DIR
        assert os.path.isdir(SAMPLE_DATA_DIR)


class TestDocumentLoader:
    """Test document loading and splitting."""

    def test_load_sample_documents(self):
        from shared.document_loader import load_sample_documents
        docs = load_sample_documents()
        assert len(docs) > 0
        assert all(hasattr(d, "page_content") for d in docs)

    def test_split_documents(self):
        from shared.document_loader import split_documents
        docs = [Document(page_content="A" * 1000, metadata={"source": "test"})]
        chunks = split_documents(docs, chunk_size=200, chunk_overlap=20)
        assert len(chunks) > 1
        assert all(len(c.page_content) <= 200 for c in chunks)

    def test_load_and_split(self):
        from shared.document_loader import load_and_split
        chunks = load_and_split()
        assert len(chunks) > 0
        assert all(len(c.page_content) <= 500 for c in chunks)


class TestPrompts:
    """Test that prompts are properly defined."""

    def test_rag_prompt_exists(self):
        from shared.prompts import RAG_PROMPT
        assert RAG_PROMPT is not None
        assert "context" in RAG_PROMPT.messages[1].prompt.template

    def test_relevance_grader_prompt(self):
        from shared.prompts import RELEVANCE_GRADER_PROMPT
        assert RELEVANCE_GRADER_PROMPT is not None

    def test_hallucination_grader_prompt(self):
        from shared.prompts import HALLUCINATION_GRADER_PROMPT
        assert HALLUCINATION_GRADER_PROMPT is not None

    def test_answer_grader_prompt(self):
        from shared.prompts import ANSWER_GRADER_PROMPT
        assert ANSWER_GRADER_PROMPT is not None

    def test_query_rewriter_prompt(self):
        from shared.prompts import QUERY_REWRITER_PROMPT
        assert QUERY_REWRITER_PROMPT is not None

    def test_router_prompt(self):
        from shared.prompts import ROUTER_PROMPT
        assert ROUTER_PROMPT is not None


class TestWebSearch:
    """Test web search module."""

    @patch("shared.web_search.TAVILY_API_KEY", "")
    @patch("shared.web_search._duckduckgo_search")
    def test_web_search_uses_duckduckgo_fallback(self, mock_ddg):
        from shared.web_search import web_search
        mock_ddg.return_value = [Document(page_content="test", metadata={})]
        results = web_search("test query")
        mock_ddg.assert_called_once()
        assert len(results) > 0

    @patch("shared.web_search.TAVILY_API_KEY", "fake-key")
    @patch("shared.web_search._tavily_search")
    def test_web_search_uses_tavily_when_key_set(self, mock_tavily):
        from shared.web_search import web_search
        mock_tavily.return_value = [Document(page_content="test", metadata={})]
        results = web_search("test query")
        mock_tavily.assert_called_once()
        assert len(results) > 0
