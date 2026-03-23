from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from typing import Any, Iterable

from .config import SearchConfig
from .file_access import WorkspaceFileAccess
from .indexing import _db_path
from .openai_embedder import OpenAIEmbeddingClient, _embed_with_retries, ensure_embeddings


@dataclass(frozen=True)
class SemanticCandidate:
    path: str
    chunk_id: int
    chunk_index: int
    snippet: str
    score: float


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    # Assume non-zero vectors; guard anyway.
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def _truncate_snippet(text: str, max_chars: int) -> str:
    # Keep it stable and readable.
    t = text.strip()
    if len(t) <= max_chars:
        return t
    return t[: max_chars - 3].rstrip() + "..."


def _fetch_candidate_paths_from_lexical(
    lexical_results: list[dict[str, Any]], max_paths: int
) -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()
    for r in lexical_results:
        p = r.get("path")
        if isinstance(p, str) and p not in seen:
            seen.add(p)
            paths.append(p)
            if len(paths) >= max_paths:
                break
    return paths


def semantic_search_candidates(
    config: SearchConfig,
    *,
    query: str,
    lexical_results: list[dict[str, Any]] | None = None,
    path_globs: list[str] | None = None,
    top_k: int = 10,
    semantic_scan_paths_limit: int = 200,
) -> list[dict[str, Any]]:
    """
    Semantic retrieval only.

    Returns:
      [{ path, chunkId, snippet, score }]
    """
    if not config.openai_api_key:
        return []

    if not query.strip():
        return []

    fa = WorkspaceFileAccess(config)
    # Ensure chunks exist and embeddings are present for the embedding model.
    ensure_embeddings(config, path_globs=path_globs, force_rebuild_chunks=False)

    db = _db_path(config)
    con = sqlite3.connect(db)
    try:
        cur = con.cursor()
        # Embed the query.
        client = OpenAIEmbeddingClient(api_key=config.openai_api_key)
        [query_vec] = _embed_with_retries(client, model=config.embeddings_model, texts=[query])

        candidate_paths: list[str] | None = None
        if lexical_results:
            # Narrow semantic scan to lexical-hit paths when possible.
            candidate_paths = _fetch_candidate_paths_from_lexical(
                lexical_results, max_paths=semantic_scan_paths_limit
            )

        # Fetch chunk embeddings and compute cosine similarity.
        # If candidate_paths is set, constrain scan to those.
        if candidate_paths:
            placeholders = ",".join("?" for _ in candidate_paths)
            cur.execute(
                f"""
                SELECT c.path, c.chunk_index, c.chunk_id, c.text, e.embedding_json
                FROM chunks c
                JOIN embeddings e
                  ON e.chunk_id = c.chunk_id AND e.model = ?
                WHERE c.path IN ({placeholders})
                """,
                [config.embeddings_model, *candidate_paths],
            )
        else:
            cur.execute(
                """
                SELECT c.path, c.chunk_index, c.chunk_id, c.text, e.embedding_json
                FROM chunks c
                JOIN embeddings e
                  ON e.chunk_id = c.chunk_id AND e.model = ?
                """,
                (config.embeddings_model,),
            )

        scored: list[SemanticCandidate] = []
        for path, chunk_index, chunk_id, text, embedding_json in cur.fetchall():
            try:
                emb = json.loads(embedding_json)
            except Exception:
                continue
            if not isinstance(emb, list):
                continue
            sim = _cosine_similarity(query_vec, emb)
            scored.append(
                SemanticCandidate(
                    path=str(path),
                    chunk_id=int(chunk_id),
                    chunk_index=int(chunk_index),
                    snippet=_truncate_snippet(str(text), config.max_snippet_chars),
                    score=sim,
                )
            )

        scored.sort(key=lambda c: c.score, reverse=True)
        top = scored[:top_k]
        return [
            {
                "path": c.path,
                "chunkId": c.chunk_id,
                "chunkIndex": c.chunk_index,
                "snippet": c.snippet,
                "score": c.score,
            }
            for c in top
        ]
    finally:
        con.close()


def hybrid_search(
    config: SearchConfig,
    *,
    query: str,
    fa: WorkspaceFileAccess,
    lexical_results: list[dict[str, Any]],
    max_results: int = 10,
    path_globs: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Merge lexical matches with semantic candidates:
    - attach lexical matches to persisted chunk IDs by using char offsets
    - dedupe by `(path, chunkId)`
    - normalize lexical/semantic scores then produce a weighted final score
    """

    if not lexical_results:
        # No lexical grounding; semantic-only.
        semantic = semantic_search_candidates(
            config,
            query=query,
            lexical_results=[],
            path_globs=path_globs,
            top_k=max_results,
        )
        return [
            {"path": r["path"], "score": float(r["score"]), "snippet": r["snippet"], "matchRanges": []}
            for r in semantic
        ]

    db = _db_path(config)
    con = sqlite3.connect(db)
    try:
        cur = con.cursor()

        # Semantic candidates (more than max_results, then rerank).
        semantic = semantic_search_candidates(
            config,
            query=query,
            lexical_results=lexical_results,
            path_globs=path_globs,
            top_k=max_results * 5,
        )

        # Build chunk-interval cache for lexical results paths.
        lexical_paths = sorted({r["path"] for r in lexical_results if isinstance(r.get("path"), str)})
        if lexical_paths:
            placeholders = ",".join("?" for _ in lexical_paths)
            cur.execute(
                f"""
                SELECT chunk_id, chunk_index, path, start_char, end_char
                FROM chunks
                WHERE path IN ({placeholders})
                """,
                lexical_paths,
            )
        else:
            cur.execute("SELECT chunk_id, chunk_index, path, start_char, end_char FROM chunks LIMIT 0")

        intervals_by_path: dict[str, list[tuple[int, int, int, int]]] = {}
        # path -> [(chunk_id, chunk_index, start_char, end_char), ...]
        for chunk_id, chunk_index, path, start_char, end_char in cur.fetchall():
            path_s = str(path)
            intervals_by_path.setdefault(path_s, []).append(
                (int(chunk_id), int(chunk_index), int(start_char), int(end_char))
            )

        for v in intervals_by_path.values():
            v.sort(key=lambda t: (t[2], t[3]))

        def attach_chunk_id_to_lexical_result(r: dict[str, Any]) -> tuple[int | None, int | None]:
            path = r.get("path")
            if not isinstance(path, str):
                return None, None
            match_ranges = r.get("matchRanges") or []
            if not match_ranges:
                return None, None
            first = match_ranges[0] or {}
            s = first.get("start")
            if not isinstance(s, int):
                return None, None
            for chunk_id, chunk_index, start_char, end_char in intervals_by_path.get(path, []):
                if start_char <= s < end_char:
                    return chunk_id, chunk_index
            return None, None

        # Normalize scores separately to [0,1] to keep weights meaningful.
        lex_scores = [float(r.get("score", 0.0)) for r in lexical_results]
        sem_scores = [float(r.get("score", 0.0)) for r in semantic]

        def minmax(vals: list[float]) -> dict[str, float]:
            if not vals:
                return {"min": 0.0, "max": 0.0}
            return {"min": min(vals), "max": max(vals)}

        lex_mm = minmax(lex_scores)
        sem_mm = minmax(sem_scores)

        def norm(val: float, mm: dict[str, float]) -> float:
            mn = mm["min"]
            mx = mm["max"]
            if mx <= mn:
                return 1.0 if val >= mx else 0.0
            return (val - mn) / (mx - mn)

        semantic_by_key: dict[tuple[str, int], dict[str, Any]] = {}
        for s in semantic:
            path = s.get("path")
            chunk_id = s.get("chunkId")
            if not isinstance(path, str) or not isinstance(chunk_id, int):
                continue
            semantic_by_key[(path, chunk_id)] = s

        merged: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, int]] = set()

        for r in lexical_results:
            path = r.get("path")
            if not isinstance(path, str):
                continue
            lex_chunk_id, _chunk_index = attach_chunk_id_to_lexical_result(r)

            key: tuple[str, int] | None = None
            if lex_chunk_id is not None:
                key = (path, lex_chunk_id)

            lex_score = float(r.get("score", 0.0))
            lex_n = norm(lex_score, lex_mm)

            if key is not None and key in semantic_by_key:
                sem = semantic_by_key[key]
                sem_score = float(sem.get("score", 0.0))
                sem_n = norm(sem_score, sem_mm)
                combined = (config.lexical_weight * lex_n) + (config.semantic_weight * sem_n)
                merged.append(
                    {
                        "path": path,
                        "score": combined,
                        "snippet": str(r.get("snippet", sem.get("snippet", ""))),
                        "matchRanges": r.get("matchRanges", []),
                    }
                )
                seen_keys.add(key)
            else:
                combined = config.lexical_weight * lex_n
                merged.append(
                    {
                        "path": path,
                        "score": combined,
                        "snippet": str(r.get("snippet", "")),
                        "matchRanges": r.get("matchRanges", []),
                    }
                )

        # Add semantic-only candidates (not already covered by lexical+chunk mapping).
        for s in semantic:
            path = s.get("path")
            chunk_id = s.get("chunkId")
            if not isinstance(path, str) or not isinstance(chunk_id, int):
                continue
            key = (path, chunk_id)
            if key in seen_keys:
                continue
            sem_score = float(s.get("score", 0.0))
            sem_n = norm(sem_score, sem_mm)
            merged.append(
                {
                    "path": path,
                    "score": config.semantic_weight * sem_n,
                    "snippet": str(s.get("snippet", "")),
                    "matchRanges": [],
                }
            )

        # Final sort and cut.
        merged.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
        return merged[:max_results]
    finally:
        con.close()

