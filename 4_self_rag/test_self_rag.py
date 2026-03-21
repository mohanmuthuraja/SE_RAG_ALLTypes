"""
Tests for Self RAG.

These tests verify the self-reflection logic WITHOUT calling real LLMs.
We mock the LLM calls so tests are fast, free, and deterministic.

Key things we test:
    - GraphState includes retry_count
    - Routing logic (decide_after_hallucination, decide_after_grading)
    - Max retries safety net prevents infinite loops
"""

import os
import sys
import pytest
from unittest.mock import patch, MagicMock

# Add the project root to Python's path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Add the self_rag directory itself so we can import its modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from state import GraphState
from nodes import (
    decide_after_hallucination,
    decide_after_grading,
    transform_query,
    MAX_RETRIES,
)


# =====================================================================
# Test 1: State includes retry_count
# =====================================================================

class TestGraphState:
    """Test that GraphState has the right fields, including retry_count."""

    def test_state_has_retry_count(self):
        """retry_count is a required field in GraphState."""
        state: GraphState = {
            "question": "What is AI?",
            "generation": "AI is...",
            "documents": ["doc1", "doc2"],
            "retry_count": 0,
        }
        assert state["retry_count"] == 0

    def test_state_retry_count_increments(self):
        """retry_count can be incremented to track retries."""
        state: GraphState = {
            "question": "What is AI?",
            "generation": "",
            "documents": [],
            "retry_count": 0,
        }
        # Simulate incrementing (as transform_query does)
        state["retry_count"] += 1
        assert state["retry_count"] == 1

    def test_state_all_fields_present(self):
        """GraphState should have exactly these 4 fields."""
        annotations = GraphState.__annotations__
        assert "question" in annotations
        assert "generation" in annotations
        assert "documents" in annotations
        assert "retry_count" in annotations


# =====================================================================
# Test 2: Routing logic - decide_after_hallucination
# =====================================================================

class TestDecideAfterHallucination:
    """Test the hallucination routing decision."""

    def test_grounded_goes_to_grade_answer(self):
        """If answer is grounded in docs, proceed to answer quality check."""
        state = {
            "hallucination_grade": "grounded",
            "retry_count": 0,
        }
        assert decide_after_hallucination(state) == "grade_answer"

    def test_not_grounded_with_retries_goes_to_transform(self):
        """If answer has hallucinations and retries left, rewrite query."""
        state = {
            "hallucination_grade": "not_grounded",
            "retry_count": 0,  # 0 < MAX_RETRIES (3), so we can retry
        }
        assert decide_after_hallucination(state) == "transform_query"

    def test_not_grounded_at_max_retries_goes_to_end(self):
        """If answer has hallucinations but no retries left, give up."""
        state = {
            "hallucination_grade": "not_grounded",
            "retry_count": MAX_RETRIES,  # 3 >= MAX_RETRIES, no more retries
        }
        assert decide_after_hallucination(state) == "end"

    def test_not_grounded_over_max_retries_goes_to_end(self):
        """Even if retry_count exceeds MAX_RETRIES, still ends."""
        state = {
            "hallucination_grade": "not_grounded",
            "retry_count": MAX_RETRIES + 5,
        }
        assert decide_after_hallucination(state) == "end"


# =====================================================================
# Test 3: Routing logic - decide_after_grading
# =====================================================================

class TestDecideAfterGrading:
    """Test the answer quality routing decision."""

    def test_useful_answer_goes_to_end(self):
        """If the answer is useful, we're done!"""
        state = {
            "answer_grade": "useful",
            "retry_count": 0,
        }
        assert decide_after_grading(state) == "end"

    def test_useful_answer_goes_to_end_even_with_retries(self):
        """A useful answer ends the loop regardless of retry count."""
        state = {
            "answer_grade": "useful",
            "retry_count": 2,
        }
        assert decide_after_grading(state) == "end"

    def test_not_useful_with_retries_goes_to_transform(self):
        """If answer isn't useful and retries left, rewrite query."""
        state = {
            "answer_grade": "not_useful",
            "retry_count": 1,  # 1 < MAX_RETRIES (3), so we can retry
        }
        assert decide_after_grading(state) == "transform_query"

    def test_not_useful_at_max_retries_goes_to_end(self):
        """If answer isn't useful but no retries left, give up."""
        state = {
            "answer_grade": "not_useful",
            "retry_count": MAX_RETRIES,  # 3 >= MAX_RETRIES, no more retries
        }
        assert decide_after_grading(state) == "end"


# =====================================================================
# Test 4: Max retries prevents infinite loops
# =====================================================================

class TestMaxRetries:
    """Verify that the retry_count safety net works correctly."""

    def test_max_retries_constant_is_3(self):
        """MAX_RETRIES should be 3 (reasonable limit)."""
        assert MAX_RETRIES == 3

    def test_transform_query_increments_retry_count(self):
        """transform_query must increment retry_count to prevent infinite loops."""
        with patch("nodes.get_llm") as mock_get_llm, \
             patch("nodes.QUERY_REWRITER_PROMPT") as mock_prompt:
            mock_llm = MagicMock()
            mock_get_llm.return_value = mock_llm

            # Mock the full chain: PROMPT | llm | StrOutputParser()
            mock_pipe = MagicMock()
            mock_pipe.__or__ = MagicMock(return_value=mock_pipe)
            mock_pipe.invoke.return_value = "Better question about AI?"
            mock_prompt.__or__ = MagicMock(return_value=mock_pipe)

            state = {
                "question": "What is AI?",
                "retry_count": 1,
            }
            result = transform_query(state)

            # retry_count should have increased by 1
            assert result["retry_count"] == 2

    def test_all_retries_exhausted_leads_to_end(self):
        """After MAX_RETRIES, both decision functions should route to end."""
        # Hallucination check fails at max retries
        state_hallucination = {
            "hallucination_grade": "not_grounded",
            "retry_count": MAX_RETRIES,
        }
        assert decide_after_hallucination(state_hallucination) == "end"

        # Answer quality check fails at max retries
        state_answer = {
            "answer_grade": "not_useful",
            "retry_count": MAX_RETRIES,
        }
        assert decide_after_grading(state_answer) == "end"

    def test_retry_count_zero_allows_retries(self):
        """At retry_count 0, both failure paths should allow retries."""
        state_hallucination = {
            "hallucination_grade": "not_grounded",
            "retry_count": 0,
        }
        assert decide_after_hallucination(state_hallucination) == "transform_query"

        state_answer = {
            "answer_grade": "not_useful",
            "retry_count": 0,
        }
        assert decide_after_grading(state_answer) == "transform_query"

    def test_each_retry_count_value(self):
        """Test every retry_count value from 0 to MAX_RETRIES."""
        for i in range(MAX_RETRIES):
            # Should still allow retries
            state = {"hallucination_grade": "not_grounded", "retry_count": i}
            assert decide_after_hallucination(state) == "transform_query", \
                f"Should allow retry at count {i}"

        # At MAX_RETRIES, should stop
        state = {"hallucination_grade": "not_grounded", "retry_count": MAX_RETRIES}
        assert decide_after_hallucination(state) == "end", \
            f"Should stop at count {MAX_RETRIES}"
