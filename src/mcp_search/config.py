from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import FrozenSet


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True)
class SearchConfig:
    workspace_root: Path
    index_dir: Path
    openai_api_key: str | None
    embeddings_model: str
    chunk_size: int
    chunk_overlap: int
    max_file_bytes: int
    max_snippet_chars: int
    exclude_hidden: bool
    # Rough, safety-oriented excludes.
    excluded_dir_names: FrozenSet[str]
    excluded_file_suffixes: FrozenSet[str]
    # Limit semantic retrieval scan for performance.
    max_chunks_for_semantic_fullscan: int
    # Hybrid weighting.
    lexical_weight: float
    semantic_weight: float

    @staticmethod
    def from_env() -> "SearchConfig":
        workspace_root = Path(os.getenv("WORKSPACE_ROOT", ".")).resolve()
        index_dir = Path(os.getenv("INDEX_DIR", ".mcp_search_index")).resolve()
        openai_api_key = os.getenv("OPENAI_API_KEY")
        embeddings_model = os.getenv("EMBEDDINGS_MODEL", "text-embedding-3-small")
        chunk_size = int(os.getenv("CHUNK_SIZE", "900"))
        chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "150"))
        max_file_bytes = int(os.getenv("MAX_FILE_BYTES", "2000000"))
        max_snippet_chars = int(os.getenv("MAX_SNIPPET_CHARS", "420"))
        exclude_hidden = _env_bool("ALLOWLIST_EXCLUDE_HIDDEN", True)
        excluded_dir_names: FrozenSet[str] = frozenset(
            {
                ".git",
                ".hg",
                ".svn",
                ".idea",
                ".vscode",
                ".cursor",
                "__pycache__",
                "node_modules",
                ".venv",
                "venv",
                "dist",
                "build",
                "target",
                ".mcp_search_index",
                ".pytest_cache",
            }
        )
        excluded_file_suffixes: FrozenSet[str] = frozenset(
            {
                ".png",
                ".jpg",
                ".jpeg",
                ".gif",
                ".webp",
                ".bmp",
                ".ico",
                ".pdf",
                ".zip",
                ".gz",
                ".tar",
                ".7z",
                ".rar",
                ".exe",
                ".dll",
                ".so",
                ".dylib",
                ".wasm",
                ".class",
                ".jar",
                ".mp3",
                ".mp4",
                ".mov",
                ".avi",
                ".mkv",
                ".wav",
                ".ogg",
                ".image",
                ".font",
                ".ttf",
                ".otf",
            }
        )
        max_chunks_for_semantic_fullscan = int(
            os.getenv("MAX_CHUNKS_FOR_SEMANTIC_FULLSCAN", "5000")
        )
        lexical_weight = float(os.getenv("LEXICAL_WEIGHT", "0.6"))
        semantic_weight = float(os.getenv("SEMANTIC_WEIGHT", "0.4"))
        return SearchConfig(
            workspace_root=workspace_root,
            index_dir=index_dir,
            openai_api_key=openai_api_key,
            embeddings_model=embeddings_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_file_bytes=max_file_bytes,
            max_snippet_chars=max_snippet_chars,
            exclude_hidden=exclude_hidden,
            excluded_dir_names=excluded_dir_names,
            excluded_file_suffixes=excluded_file_suffixes,
            max_chunks_for_semantic_fullscan=max_chunks_for_semantic_fullscan,
            lexical_weight=lexical_weight,
            semantic_weight=semantic_weight,
        )

