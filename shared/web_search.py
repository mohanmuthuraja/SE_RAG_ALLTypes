"""
Web Search module.

Provides web search capability using Tavily (recommended) or DuckDuckGo (free fallback).
Used by Corrective RAG, Web Search RAG, and Adaptive RAG.
"""

from langchain_core.documents import Document
from shared.config import TAVILY_API_KEY


def web_search(query: str, max_results: int = 3) -> list[Document]:
    """
    Search the web and return results as Document objects.

    Uses Tavily if API key is available, otherwise falls back to DuckDuckGo.

    Args:
        query: Search query string
        max_results: Number of results to return (default: 3)

    Returns:
        List of Document objects with web search results
    """
    if TAVILY_API_KEY:
        return _tavily_search(query, max_results)
    else:
        return _duckduckgo_search(query, max_results)


def _tavily_search(query: str, max_results: int) -> list[Document]:
    """Search using Tavily API (better quality, requires API key)."""
    from tavily import TavilyClient

    client = TavilyClient(api_key=TAVILY_API_KEY)
    results = client.search(query, max_results=max_results)

    documents = []
    for result in results.get("results", []):
        doc = Document(
            page_content=result.get("content", ""),
            metadata={"source": result.get("url", ""), "title": result.get("title", "")},
        )
        documents.append(doc)

    return documents


def _duckduckgo_search(query: str, max_results: int) -> list[Document]:
    """Search using DuckDuckGo (free, no API key needed)."""
    from langchain_community.tools import DuckDuckGoSearchResults

    search = DuckDuckGoSearchResults(num_results=max_results)
    results = search.invoke(query)

    # DuckDuckGo returns a string, convert to Document
    doc = Document(
        page_content=str(results),
        metadata={"source": "duckduckgo_search"},
    )
    return [doc]
