from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from .config import SearchConfig


def _is_probably_binary(text: str) -> bool:
    # Very cheap heuristic: null bytes suggest binary.
    return "\x00" in text


def _guess_language_from_path(rel_path: str) -> str | None:
    ext = Path(rel_path).suffix.lower().lstrip(".")
    if not ext:
        return None
    # A small subset is enough for metadata; search works regardless.
    mapping = {
        "py": "python",
        "js": "javascript",
        "ts": "typescript",
        "tsx": "tsx",
        "jsx": "jsx",
        "go": "go",
        "rs": "rust",
        "java": "java",
        "kt": "kotlin",
        "c": "c",
        "h": "c",
        "cpp": "cpp",
        "cs": "csharp",
        "rb": "ruby",
        "php": "php",
        "json": "json",
        "yaml": "yaml",
        "yml": "yaml",
        "toml": "toml",
        "md": "markdown",
        "txt": "text",
        "sql": "sql",
    }
    return mapping.get(ext, ext)


@dataclass(frozen=True)
class FileMeta:
    path: str
    size: int
    mtime_ns: int
    language: str | None


class WorkspaceFileAccess:
    """
    Read-only workspace access with hard guardrails:
    - prevent path traversal
    - exclude hidden/known-bad dirs
    - skip suspicious file types/sizes
    """

    def __init__(self, config: SearchConfig):
        self._cfg = config

    def resolve_rel_path(self, rel_path: str) -> Path:
        # Normalize and ensure we stay under workspace_root.
        # rel_path is expected to be relative; still defend against ../.
        candidate = (self._cfg.workspace_root / rel_path).resolve()
        root_resolved = self._cfg.workspace_root.resolve()
        if root_resolved not in candidate.parents and candidate != root_resolved:
            raise ValueError("Path escapes WORKSPACE_ROOT")
        return candidate

    def _should_exclude_path(self, abs_path: Path) -> bool:
        try:
            rel = abs_path.relative_to(self._cfg.workspace_root)
        except ValueError:
            return True

        parts = rel.parts
        for part in parts[:-1]:
            if self._cfg.exclude_hidden and part.startswith("."):
                return True
            if part in self._cfg.excluded_dir_names:
                return True

        # Exclude common file types.
        suffix = abs_path.suffix.lower()
        if suffix and suffix in self._cfg.excluded_file_suffixes:
            return True

        # Exclude overly-large files.
        try:
            size = abs_path.stat().st_size
        except OSError:
            return True
        if size > self._cfg.max_file_bytes:
            return True

        return False

    def iter_allowed_files(
        self, root_rel: str = ".", path_globs: list[str] | None = None
    ) -> Iterator[Path]:
        root_abs = self.resolve_rel_path(root_rel)
        if not root_abs.exists():
            return

        globs = path_globs or []
        # If path_globs provided, treat them as include patterns against rel paths.
        # Implemented manually to keep dependencies minimal.
        for dirpath, dirnames, filenames in os.walk(root_abs):
            # Optionally prune hidden directories early.
            dir_rel = Path(dirpath).relative_to(self._cfg.workspace_root)
            if self._cfg.exclude_hidden:
                dirnames[:] = [d for d in dirnames if not d.startswith(".")]

            for fname in filenames:
                abs_path = Path(dirpath) / fname
                if self._should_exclude_path(abs_path):
                    continue

                if globs:
                    rel = abs_path.relative_to(self._cfg.workspace_root).as_posix()
                    matched = False
                    for g in globs:
                        # Basic glob match with fnmatch (shell-style).
                        import fnmatch

                        if fnmatch.fnmatch(rel, g):
                            matched = True
                            break
                    if not matched:
                        continue

                yield abs_path

    def get_file_meta(self, rel_path: str) -> FileMeta:
        abs_path = self.resolve_rel_path(rel_path)
        if not abs_path.exists() or not abs_path.is_file():
            raise FileNotFoundError(rel_path)
        if self._should_exclude_path(abs_path):
            raise ValueError("File excluded by safety allowlist")
        st = abs_path.stat()
        rel_posix = abs_path.relative_to(self._cfg.workspace_root).as_posix()
        return FileMeta(
            path=rel_posix,
            size=st.st_size,
            mtime_ns=st.st_mtime_ns,
            language=_guess_language_from_path(rel_posix),
        )

    def read_file_text(
        self,
        rel_path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        meta = self.get_file_meta(rel_path)
        abs_path = self.resolve_rel_path(rel_path)

        # Read full text but cap size by MAX_FILE_BYTES (enforced in get_file_meta).
        # Use errors="replace" to keep server robust.
        with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
            if start_line is None and end_line is None:
                return f.read()

            # Line slicing (1-indexed in the tool).
            lines = f.readlines()
            s = max((start_line or 1) - 1, 0)
            e = (end_line if end_line is not None else len(lines))
            e = min(e, len(lines))
            if s >= e:
                return ""
            return "".join(lines[s:e])

    def get_file_tree(
        self,
        root_rel: str = ".",
        path_globs: list[str] | None = None,
        max_depth: int = 6,
    ) -> list[dict]:
        root_abs = self.resolve_rel_path(root_rel)
        results: list[dict] = []

        if not root_abs.exists():
            return results

        root_depth = len(root_abs.relative_to(self._cfg.workspace_root).parts)

        for abs_path in root_abs.rglob("*"):
            rel_depth = len(abs_path.relative_to(self._cfg.workspace_root).parts)
            if rel_depth - root_depth > max_depth:
                continue

            try:
                rel_posix = abs_path.relative_to(self._cfg.workspace_root).as_posix()
            except ValueError:
                continue

            if self._should_exclude_path(abs_path):
                continue

            if path_globs:
                matched = False
                import fnmatch

                for g in path_globs:
                    if fnmatch.fnmatch(rel_posix, g):
                        matched = True
                        break
                if not matched:
                    continue

            if abs_path.is_dir():
                results.append(
                    {
                        "path": rel_posix,
                        "type": "dir",
                        "size": None,
                        "mtime_ns": abs_path.stat().st_mtime_ns,
                    }
                )
            elif abs_path.is_file():
                results.append(
                    {
                        "path": rel_posix,
                        "type": "file",
                        "size": abs_path.stat().st_size,
                        "mtime_ns": abs_path.stat().st_mtime_ns,
                    }
                )

        # Deterministic ordering
        results.sort(key=lambda x: (x["type"], x["path"]))
        return results

