from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import SearchConfig
from .file_access import WorkspaceFileAccess


@dataclass(frozen=True)
class LexicalMatch:
    path: str
    score: float
    snippet: str
    match_ranges: list[dict]


def _make_snippet(content: str, match_start: int, match_end: int, radius: int) -> str:
    s = max(match_start - radius, 0)
    e = min(match_end + radius, len(content))
    snippet = content[s:e]
    # Compact whitespace for readability.
    snippet = re.sub(r"[ \t]+", " ", snippet)
    snippet = re.sub(r"\n{3,}", "\n\n", snippet)
    return snippet.strip()


def search_lexical(
    config: SearchConfig,
    fa: WorkspaceFileAccess,
    query: str,
    path_globs: list[str] | None = None,
    max_results: int = 10,
) -> list[dict]:
    if not query.strip():
        return []

    needle = query.lower()
    snippet_radius_chars = config.max_snippet_chars

    candidates: list[LexicalMatch] = []

    for abs_path in fa.iter_allowed_files(path_globs=path_globs):
        rel_path = abs_path.relative_to(config.workspace_root).as_posix()

        try:
            text = fa.read_file_text(rel_path)
        except (ValueError, FileNotFoundError, OSError):
            continue

        if not text:
            continue

        haystack = text.lower()
        if needle not in haystack:
            continue

        # Find up to N matches per file; then create results per match.
        # This keeps latency bounded for frequent terms.
        max_matches_per_file = 3
        match_count = 0
        start = 0
        while match_count < max_matches_per_file:
            idx = haystack.find(needle, start)
            if idx < 0:
                break
            match_start = idx
            match_end = idx + len(query)
            snippet = _make_snippet(text, match_start, match_end, radius=snippet_radius_chars)

            # A tiny lexical scoring heuristic:
            # - earlier match => higher
            # - more matches in the same file => slightly higher
            # Normalize by content length.
            earliest = match_start / max(1, len(text))
            score = (1.0 - earliest) + (0.15 * (match_count + 1))

            candidates.append(
                LexicalMatch(
                    path=rel_path,
                    score=score,
                    snippet=snippet,
                    match_ranges=[{"start": match_start, "end": match_end}],
                )
            )
            match_count += 1
            start = match_end

    candidates.sort(key=lambda m: m.score, reverse=True)
    top = candidates[: max_results]
    return [
        {
            "path": m.path,
            "score": m.score,
            "snippet": m.snippet,
            "matchRanges": m.match_ranges,
        }
        for m in top
    ]

