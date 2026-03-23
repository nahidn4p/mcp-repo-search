from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import SearchConfig
from .file_access import WorkspaceFileAccess


@dataclass(frozen=True)
class Chunk:
    path: str
    chunk_index: int
    start_char: int
    end_char: int
    text: str


def _iter_word_spans(text: str) -> Iterable[tuple[int, int]]:
    # Tokenize by whitespace-delimited words while preserving char spans.
    # This is an approximation of "tokens" without extra dependencies.
    start = None
    for i, ch in enumerate(text):
        if ch.isspace():
            if start is not None:
                yield (start, i)
                start = None
        else:
            if start is None:
                start = i
    if start is not None:
        yield (start, len(text))


def chunk_text(
    text: str, *, chunk_size_words: int, chunk_overlap_words: int
) -> list[tuple[int, int, str]]:
    """
    Create overlapping chunks based on word spans.
    Returns: [(start_char, end_char, chunk_text), ...]
    """
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be > 0")
    if chunk_overlap_words < 0:
        raise ValueError("chunk_overlap_words must be >= 0")

    spans = list(_iter_word_spans(text))
    if not spans:
        return []

    chunks: list[tuple[int, int, str]] = []
    w = len(spans)

    step = max(1, chunk_size_words - chunk_overlap_words)
    i = 0
    chunk_idx = 0
    while i < w:
        j = min(i + chunk_size_words, w)
        start_char = spans[i][0]
        end_char = spans[j - 1][1]
        chunk_text_value = text[start_char:end_char].strip()
        if chunk_text_value:
            chunks.append((start_char, end_char, chunk_text_value))
            chunk_idx += 1
        i += step

    return chunks


def _db_path(config: SearchConfig) -> Path:
    return config.index_dir / "mcp_search.sqlite3"


def ensure_schema(config: SearchConfig) -> None:
    db = _db_path(config)
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    try:
        cur = con.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS files (
              path TEXT PRIMARY KEY,
              mtime_ns INTEGER NOT NULL,
              size INTEGER NOT NULL,
              indexed_at_ns INTEGER NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
              chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
              path TEXT NOT NULL,
              chunk_index INTEGER NOT NULL,
              start_char INTEGER NOT NULL,
              end_char INTEGER NOT NULL,
              text TEXT NOT NULL,
              UNIQUE(path, chunk_index)
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path)
            """
        )
        con.commit()
    finally:
        con.close()


def _delete_path_chunks(con: sqlite3.Connection, path: str) -> None:
    cur = con.cursor()
    cur.execute("DELETE FROM chunks WHERE path = ?", (path,))
    # Embeddings are stored in a later todo; if present, delete them too.
    try:
        cur.execute("DELETE FROM embeddings WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE path = ?)", (path,))
    except sqlite3.OperationalError:
        # embeddings table doesn't exist yet
        pass


def build_chunk_index(
    config: SearchConfig,
    fa: WorkspaceFileAccess,
    *,
    path_globs: list[str] | None = None,
    force: bool = False,
) -> dict[str, int]:
    """
    Builds/updates the `chunks` table for searchable documents.
    Returns simple stats.
    """
    ensure_schema(config)
    db = _db_path(config)
    con = sqlite3.connect(db)
    stats = {"files_indexed": 0, "chunks_added": 0}
    try:
        cur = con.cursor()
        now_ns = int(__import__("time").time() * 1_000_000_000)
        # Iterate allowed files and update only stale ones.
        for abs_path in fa.iter_allowed_files(path_globs=path_globs):
            rel_path = abs_path.relative_to(config.workspace_root).as_posix()
            if force:
                file_needs_update = True
            else:
                meta = fa.get_file_meta(rel_path)
                cur.execute("SELECT mtime_ns FROM files WHERE path = ?", (rel_path,))
                row = cur.fetchone()
                file_needs_update = row is None or int(row[0]) != meta.mtime_ns

            if not file_needs_update:
                continue

            # Read text and chunk.
            text = fa.read_file_text(rel_path)
            chunks = chunk_text(
                text,
                chunk_size_words=config.chunk_size,
                chunk_overlap_words=config.chunk_overlap,
            )

            # Reset chunks for that file.
            cur.execute("DELETE FROM chunks WHERE path = ?", (rel_path,))
            cur.execute("INSERT OR REPLACE INTO files(path, mtime_ns, size, indexed_at_ns) VALUES(?,?,?,?)",
                        (rel_path, fa.get_file_meta(rel_path).mtime_ns, fa.get_file_meta(rel_path).size, now_ns))

            for chunk_i, (start_char, end_char, chunk_value) in enumerate(chunks):
                cur.execute(
                    """
                    INSERT OR REPLACE INTO chunks(path, chunk_index, start_char, end_char, text)
                    VALUES (?,?,?,?,?)
                    """,
                    (rel_path, chunk_i, start_char, end_char, chunk_value),
                )
                stats["chunks_added"] += 1

            stats["files_indexed"] += 1

        con.commit()
        return stats
    finally:
        con.close()

