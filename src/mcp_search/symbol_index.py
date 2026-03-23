from __future__ import annotations

import hashlib
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Iterable

from .config import SearchConfig
from .file_access import WorkspaceFileAccess
from .indexing import _db_path


@dataclass(frozen=True)
class SymbolRow:
    symbol_id: str
    path: str
    name: str
    kind: str
    line_no: int
    signature_snippet: str


_PY_DEF_RE = re.compile(r"^\s*(async\s+def|def)\s+([A-Za-z_]\w*)\s*\(")
_PY_CLASS_RE = re.compile(r"^\s*class\s+([A-Za-z_]\w*)\b")

_TS_FN_RE = re.compile(r"^\s*(export\s+)?function\s+([A-Za-z_]\w*)\s*\(")
_TS_CLASS_RE = re.compile(r"^\s*(export\s+)?class\s+([A-Za-z_]\w*)\b")

_GO_FN_RE = re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)\s*\(")
_RS_FN_RE = re.compile(r"^\s*fn\s+([A-Za-z_]\w*)\s*\(")


def _symbol_id(path: str, kind: str, name: str, line_no: int) -> str:
    raw = f"{path}:{kind}:{name}:{line_no}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


def _extract_symbols(text: str, rel_path: str) -> list[SymbolRow]:
    rows: list[SymbolRow] = []
    lines = text.splitlines()
    for i, line in enumerate(lines, start=1):
        m = _PY_DEF_RE.match(line)
        if m:
            name = m.group(2)
            rows.append(
                SymbolRow(
                    symbol_id=_symbol_id(rel_path, "function", name, i),
                    path=rel_path,
                    name=name,
                    kind="function",
                    line_no=i,
                    signature_snippet=line.strip()[:400],
                )
            )
            continue

        m = _PY_CLASS_RE.match(line)
        if m:
            name = m.group(1)
            rows.append(
                SymbolRow(
                    symbol_id=_symbol_id(rel_path, "class", name, i),
                    path=rel_path,
                    name=name,
                    kind="class",
                    line_no=i,
                    signature_snippet=line.strip()[:400],
                )
            )
            continue

        # JS/TS
        m = _TS_FN_RE.match(line)
        if m:
            name = m.group(2)
            rows.append(
                SymbolRow(
                    symbol_id=_symbol_id(rel_path, "function", name, i),
                    path=rel_path,
                    name=name,
                    kind="function",
                    line_no=i,
                    signature_snippet=line.strip()[:400],
                )
            )
            continue

        m = _TS_CLASS_RE.match(line)
        if m:
            name = m.group(2)
            rows.append(
                SymbolRow(
                    symbol_id=_symbol_id(rel_path, "class", name, i),
                    path=rel_path,
                    name=name,
                    kind="class",
                    line_no=i,
                    signature_snippet=line.strip()[:400],
                )
            )
            continue

        # Go
        m = _GO_FN_RE.match(line)
        if m:
            name = m.group(1)
            rows.append(
                SymbolRow(
                    symbol_id=_symbol_id(rel_path, "function", name, i),
                    path=rel_path,
                    name=name,
                    kind="function",
                    line_no=i,
                    signature_snippet=line.strip()[:400],
                )
            )
            continue

        # Rust
        m = _RS_FN_RE.match(line)
        if m:
            name = m.group(1)
            rows.append(
                SymbolRow(
                    symbol_id=_symbol_id(rel_path, "function", name, i),
                    path=rel_path,
                    name=name,
                    kind="function",
                    line_no=i,
                    signature_snippet=line.strip()[:400],
                )
            )

    return rows


def ensure_symbol_schema(config: SearchConfig) -> None:
    db = _db_path(config)
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    try:
        cur = con.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS symbol_files (
              path TEXT PRIMARY KEY,
              mtime_ns INTEGER NOT NULL,
              indexed_at_ns INTEGER NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS symbols (
              symbol_id TEXT PRIMARY KEY,
              path TEXT NOT NULL,
              name TEXT NOT NULL,
              kind TEXT NOT NULL,
              line_no INTEGER NOT NULL,
              signature_snippet TEXT NOT NULL
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_symbols_kind ON symbols(kind)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_symbols_path ON symbols(path)")
        con.commit()
    finally:
        con.close()


def build_symbol_index(
    config: SearchConfig,
    *,
    fa: WorkspaceFileAccess | None = None,
    path_globs: list[str] | None = None,
    force: bool = False,
) -> dict[str, int]:
    """
    Incrementally (re)build symbol entries for files whose mtime changed.
    """
    ensure_symbol_schema(config)
    fa = fa or WorkspaceFileAccess(config)
    db = _db_path(config)
    con = sqlite3.connect(db)
    stats = {"files_scanned": 0, "files_updated": 0, "symbols_added": 0}
    try:
        cur = con.cursor()
        now_ns = int(time.time() * 1_000_000_000)
        for abs_path in fa.iter_allowed_files(path_globs=path_globs):
            rel_path = abs_path.relative_to(config.workspace_root).as_posix()
            meta = fa.get_file_meta(rel_path)
            stats["files_scanned"] += 1

            cur.execute(
                "SELECT mtime_ns FROM symbol_files WHERE path = ?", (rel_path,)
            )
            row = cur.fetchone()
            needs_update = force or row is None or int(row[0]) != meta.mtime_ns
            if not needs_update:
                continue

            # Refresh symbols for this path.
            cur.execute("DELETE FROM symbols WHERE path = ?", (rel_path,))
            cur.execute(
                "DELETE FROM symbol_files WHERE path = ?", (rel_path,)
            )

            text = fa.read_file_text(rel_path)
            extracted = _extract_symbols(text, rel_path)
            for sym in extracted:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO symbols(symbol_id, path, name, kind, line_no, signature_snippet)
                    VALUES(?,?,?,?,?,?)
                    """,
                    (sym.symbol_id, sym.path, sym.name, sym.kind, sym.line_no, sym.signature_snippet),
                )
            cur.execute(
                "INSERT OR REPLACE INTO symbol_files(path, mtime_ns, indexed_at_ns) VALUES (?,?,?)",
                (rel_path, meta.mtime_ns, now_ns),
            )
            stats["files_updated"] += 1
            stats["symbols_added"] += len(extracted)

        con.commit()
        return stats
    finally:
        con.close()


def list_symbols(
    config: SearchConfig,
    *,
    query: str,
    kind: str | None = None,
    max_results: int = 20,
    path_globs: list[str] | None = None,
) -> list[dict]:
    if not query.strip():
        return []

    # Best-effort incremental build.
    build_symbol_index(config, path_globs=path_globs, force=False)

    db = _db_path(config)
    con = sqlite3.connect(db)
    try:
        cur = con.cursor()
        q = query.strip().lower()
        where = "lower(name) LIKE '%' || ? || '%'"
        params: list[object] = [q]

        if kind:
            kind_l = kind.strip().lower()
            where += " AND lower(kind) = ?"
            params.append(kind_l)

        # Prefer exact-ish matches first.
        # - instr gives position of substring; lower is better
        # - exact lower(name)=q comes out as instr(...)=0, handled by ordering
        cur.execute(
            f"""
            SELECT symbol_id, name, kind, path, line_no, signature_snippet
            FROM symbols
            WHERE {where}
            ORDER BY instr(lower(name), ?) ASC, name ASC
            LIMIT ?
            """,
            (
                [*params, q, max_results]
                if kind
                else [q, q, max_results]
            ),
        )

        rows = cur.fetchall()
        out: list[dict] = []
        for symbol_id, name, k, path, line_no, snippet in rows:
            out.append(
                {
                    "symbolId": symbol_id,
                    "name": name,
                    "kind": k,
                    "path": path,
                    "signatureSnippet": snippet,
                }
            )
        return out
    finally:
        con.close()

