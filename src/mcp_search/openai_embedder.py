from __future__ import annotations

import json
import sqlite3
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Iterable

from .config import SearchConfig
from .indexing import _db_path, build_chunk_index, ensure_schema
from .file_access import WorkspaceFileAccess


EMBEDDING_ENDPOINT = "https://api.openai.com/v1/embeddings"


def ensure_embeddings_table(config: SearchConfig) -> None:
    ensure_schema(config)
    db = _db_path(config)
    con = sqlite3.connect(db)
    try:
        cur = con.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
              chunk_id INTEGER NOT NULL,
              model TEXT NOT NULL,
              embedding_json TEXT NOT NULL,
              created_at_ns INTEGER NOT NULL,
              PRIMARY KEY(chunk_id, model),
              FOREIGN KEY(chunk_id) REFERENCES chunks(chunk_id)
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_embeddings_model ON embeddings(model)")
        con.commit()
    finally:
        con.close()


def _now_ns() -> int:
    return int(time.time() * 1_000_000_000)


@dataclass(frozen=True)
class OpenAIEmbeddingClient:
    api_key: str

    def embed_batch(self, *, model: str, texts: list[str]) -> list[list[float]]:
        body = {"model": model, "input": texts}
        data = json.dumps(body).encode("utf-8")

        req = urllib.request.Request(
            EMBEDDING_ENDPOINT,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            data=data,
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            raw = resp.read()
        payload = json.loads(raw.decode("utf-8"))
        # Response: { data: [ { embedding: [...] } ... ] }
        return [item["embedding"] for item in payload.get("data", [])]


def _embed_with_retries(
    client: OpenAIEmbeddingClient,
    *,
    model: str,
    texts: list[str],
    max_retries: int = 6,
) -> list[list[float]]:
    # Retry on network failures and 429/5xx.
    delay = 1.0
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return client.embed_batch(model=model, texts=texts)
        except urllib.error.HTTPError as e:
            # Read body for debugging (not returned to client).
            try:
                body = e.read().decode("utf-8", errors="replace")
            except Exception:
                body = ""
            last_err = e
            if e.code == 429 or 500 <= int(getattr(e, "code", 0) or 0) <= 599:
                time.sleep(delay)
                delay *= 2
                continue
            # Other errors are not likely to succeed on retry.
            raise RuntimeError(f"OpenAI embeddings failed: HTTP {e.code}: {body}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = e
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("OpenAI embeddings failed after retries") from last_err


def _truncate_for_embedding(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


def ensure_embeddings(
    config: SearchConfig,
    *,
    path_globs: list[str] | None = None,
    batch_size: int = 64,
    force_rebuild_chunks: bool = False,
    max_embedding_chars: int = 6000,
) -> dict[str, int]:
    """
    Ensure embeddings exist for all known chunks for the current model.
    Uses sqlite as cache (INDEX_DIR/mcp_search.sqlite3).
    """
    if not config.openai_api_key:
        return {"embedded": 0, "skipped": 0}

    ensure_embeddings_table(config)
    fa = WorkspaceFileAccess(config)
    if force_rebuild_chunks:
        build_chunk_index(config, fa, path_globs=path_globs, force=True)

    db = _db_path(config)
    con = sqlite3.connect(db)
    client = OpenAIEmbeddingClient(api_key=config.openai_api_key)

    embedded = 0
    skipped = 0
    try:
        cur = con.cursor()
        # Ensure we have chunks; if empty, build.
        cur.execute("SELECT COUNT(1) FROM chunks")
        if (cur.fetchone() or (0,))[0] == 0:
            build_chunk_index(config, fa, path_globs=path_globs, force=True)

        # Fetch all chunk ids/text where embeddings for model are missing.
        cur.execute(
            """
            SELECT c.chunk_id, c.text
            FROM chunks c
            LEFT JOIN embeddings e
              ON e.chunk_id = c.chunk_id AND e.model = ?
            WHERE e.chunk_id IS NULL
            """,
            (config.embeddings_model,),
        )
        missing = cur.fetchall()

        # Process in batches.
        total = len(missing)
        for i in range(0, total, batch_size):
            batch = missing[i : i + batch_size]
            chunk_ids = [row[0] for row in batch]
            texts = [
                _truncate_for_embedding(row[1], max_chars=max_embedding_chars)
                for row in batch
            ]
            embeddings = _embed_with_retries(
                client,
                model=config.embeddings_model,
                texts=texts,
            )
            if len(embeddings) != len(chunk_ids):
                raise RuntimeError(
                    f"OpenAI returned {len(embeddings)} embeddings for {len(chunk_ids)} inputs"
                )
            now_ns = _now_ns()
            cur.executemany(
                """
                INSERT OR REPLACE INTO embeddings(chunk_id, model, embedding_json, created_at_ns)
                VALUES(?,?,?,?)
                """,
                [
                    (chunk_id, config.embeddings_model, json.dumps(vec), now_ns)
                    for chunk_id, vec in zip(chunk_ids, embeddings)
                ],
            )
            embedded += len(chunk_ids)
            con.commit()

        # "skipped" is how many already existed.
        cur.execute(
            "SELECT COUNT(1) FROM chunks c JOIN embeddings e ON e.chunk_id=c.chunk_id AND e.model=?",
            (config.embeddings_model,),
        )
        existing = (cur.fetchone() or (0,))[0]
        skipped = max(existing, 0)
        return {"embedded": embedded, "skipped": skipped}
    finally:
        con.close()

