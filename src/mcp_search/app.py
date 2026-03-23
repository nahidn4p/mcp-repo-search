from __future__ import annotations

from typing import Any

from fastmcp import FastMCP  # type: ignore

from starlette.requests import Request  # type: ignore
from starlette.responses import PlainTextResponse  # type: ignore

from .config import SearchConfig
from .file_access import WorkspaceFileAccess
from .search_engine import SearchQuery, search as run_search
from .symbol_index import list_symbols as run_list_symbols


def create_mcp(server_name: str = "WorkspaceSearchServer") -> FastMCP:
    """
    Create a FastMCP server instance.

    Transport (stdio vs http) is selected by `fastmcp run ... --transport ...`.
    """

    mcp = FastMCP(name=server_name, mask_error_details=True)

    @mcp.custom_route("/health", methods=["GET"])
    async def health_check(request: Request) -> PlainTextResponse:
        # Lightweight readiness check for HTTP transport.
        return PlainTextResponse("OK")

    @mcp.resource("workspace://files/{path*}", description="Read-only workspace file metadata.")
    def workspace_file_metadata(path: str) -> dict[str, Any]:
        """Returns file metadata (no content). Content is available via `workspace.readFile`."""
        cfg = SearchConfig.from_env()
        fa = WorkspaceFileAccess(cfg)
        meta = fa.get_file_meta(path)
        return {
            "path": meta.path,
            "size": meta.size,
            "mtimeNs": meta.mtime_ns,
            "language": meta.language,
        }

    @mcp.tool(
        name="workspace.search",
        description="Search the workspace (lexical + optional embeddings) and return results with path/snippet citations.",
    )
    def workspace_search(
        query: str,
        scopes: list[str] | None = None,
        pathGlobs: list[str] | None = None,
        maxResults: int = 10,
    ) -> list[dict[str, Any]]:
        cfg = SearchConfig.from_env()
        q = SearchQuery(
            query=query,
            scopes=scopes,
            path_globs=pathGlobs,
            max_results=maxResults,
        )
        return run_search(cfg, q)

    @mcp.tool(
        name="workspace.readFile",
        description="Read a file from the workspace (read-only). Optionally returns a line range.",
    )
    def workspace_read_file(
        path: str,
        startLine: int | None = None,
        endLine: int | None = None,
    ) -> dict[str, Any]:
        cfg = SearchConfig.from_env()
        fa = WorkspaceFileAccess(cfg)
        meta = fa.get_file_meta(path)
        content = fa.read_file_text(path, start_line=startLine, end_line=endLine)
        return {"content": content, "language": meta.language, "path": meta.path}

    @mcp.tool(
        name="workspace.getFileTree",
        description="Get a recursive-ish file tree (read-only) with type/size/mtime.",
    )
    def workspace_get_file_tree(
        root: str = ".",
        pathGlobs: list[str] | None = None,
        maxDepth: int = 6,
    ) -> list[dict[str, Any]]:
        cfg = SearchConfig.from_env()
        fa = WorkspaceFileAccess(cfg)
        return fa.get_file_tree(root_rel=root, path_globs=pathGlobs, max_depth=maxDepth)

    @mcp.tool(
        name="workspace.listSymbols",
        description="List symbols in the workspace (heuristic; optional).",
    )
    def workspace_list_symbols(
        query: str,
        kind: str | None = None,
        maxResults: int = 20,
    ) -> list[dict[str, Any]]:
        cfg = SearchConfig.from_env()
        return run_list_symbols(cfg, query=query, kind=kind, max_results=maxResults)

    return mcp

