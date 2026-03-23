# MCP Workspace Search (FastMCP)

This repository contains a Python FastMCP server that provides read-only workspace search with citations.

## Features

- Read-only workspace access: file tree, file reads
- `workspace.search` with lexical matching (and optional semantic search via OpenAI embeddings)
- Hybrid ranking (lexical + semantic) when embeddings are enabled
- Optional symbol listing for quick navigation

## How it works

`workspace.search` always runs lexical search (exact substring matching) over an allowlisted/safe subset of the workspace.

If `OPENAI_API_KEY` is set, it also:

1. Builds a persisted chunk index (sqlite) for supported text files.
2. Computes and caches OpenAI embeddings for those chunks.
3. Runs semantic retrieval and merges semantic+lexical results with weighted scoring.

## Run

The server is meant to be started via `fastmcp run`.

### Stdio (default MCP transport)

```bash
fastmcp run src/mcp_search/entry_stdio.py
```

### HTTP

```bash
fastmcp run src/mcp_search/entry_http.py --transport http --host 0.0.0.0 --port 8000
```

## Environment variables

- `WORKSPACE_ROOT` (default: current working directory)
- `INDEX_DIR` (default: `.mcp_search_index`) - storage for the sqlite chunk/embedding/symbol cache.
- `OPENAI_API_KEY` (required for semantic/hybrid search)
- `EMBEDDINGS_MODEL` (default: `text-embedding-3-small`)
- `CHUNK_SIZE` (default: 900)
- `CHUNK_OVERLAP` (default: 150)
- `MAX_FILE_BYTES` (default: 2_000_000)
- `MAX_SNIPPET_CHARS` (default: 420)
- `ALLOWLIST_EXCLUDE_HIDDEN` (default: `true`)
- `LEXICAL_WEIGHT` (default: `0.6`)
- `SEMANTIC_WEIGHT` (default: `0.4`)
- `MAX_CHUNKS_FOR_SEMANTIC_FULLSCAN` (default: `5000`)

## Safety / limits

- The server is read-only: it only reads files from `WORKSPACE_ROOT`.
- Hidden directories (e.g. anything starting with `.`) and common build artifacts are excluded by default.
- Binary/suspicious file suffixes and files larger than `MAX_FILE_BYTES` are skipped.
- Search results include `path` and `snippet` so you can show citations.
- Semantic embedding generation happens on-demand (the first `workspace.search` that needs it).

