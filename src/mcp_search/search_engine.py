from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import SearchConfig
from .file_access import WorkspaceFileAccess
from .lexical_search import search_lexical


@dataclass(frozen=True)
class SearchQuery:
    query: str
    scopes: list[str] | None
    path_globs: list[str] | None
    max_results: int


def search(config: SearchConfig, query: SearchQuery) -> list[dict[str, Any]]:
    """
    Hybrid search:
    - Always compute lexical matches.
    - If embeddings are enabled, combine semantic candidates.
    """
    fa = WorkspaceFileAccess(config)
    lexical_results = search_lexical(
        config=config,
        fa=fa,
        query=query.query,
        path_globs=query.path_globs,
        max_results=max(query.max_results * 3, query.max_results),
    )

    # Semantic/hybrid is implemented later (vector store + embeddings).
    # For now, fall back to lexical if OpenAI key or vector store modules are unavailable.
    if not config.openai_api_key:
        return lexical_results[: query.max_results]

    try:
        from .vector_store import hybrid_search  # type: ignore

        return hybrid_search(
            config=config,
            query=query.query,
            fa=fa,
            lexical_results=lexical_results,
            max_results=query.max_results,
            path_globs=query.path_globs,
        )
    except Exception:
        # Keep server robust: never fail the whole request due to semantic indexing.
        return lexical_results[: query.max_results]

