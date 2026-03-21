"""
LLM (Large Language Model) wrapper.

This module provides a simple way to get a configured ChatOpenAI instance.
Temperature controls randomness: 0 = deterministic, 1 = creative.
"""

from langchain_openai import ChatOpenAI
from shared.config import LLM_MODEL, OPENAI_API_KEY


def get_llm(model: str = None, temperature: float = 0):
    """
    Get a configured ChatOpenAI instance.

    Args:
        model: Model name (default: gpt-4o-mini from config)
        temperature: 0 = deterministic, 1 = creative (default: 0)

    Returns:
        ChatOpenAI instance ready to use
    """
    return ChatOpenAI(
        model=model or LLM_MODEL,
        temperature=temperature,
        api_key=OPENAI_API_KEY,
    )
