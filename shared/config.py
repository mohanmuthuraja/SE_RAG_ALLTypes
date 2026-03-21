"""
Configuration module - loads environment variables and provides defaults.

This module handles all configuration for the RAG methods.
Just copy .env.example to .env and add your API keys.
"""

import os
from dotenv import load_dotenv

# Load .env file from project root
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# Model settings
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# Vector store
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", None)

# Sample data directory
SAMPLE_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "sample_data")


def get_config():
    """Return all config as a dictionary."""
    return {
        "openai_api_key": OPENAI_API_KEY,
        "tavily_api_key": TAVILY_API_KEY,
        "llm_model": LLM_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "chroma_persist_dir": CHROMA_PERSIST_DIR,
        "sample_data_dir": SAMPLE_DATA_DIR,
    }
