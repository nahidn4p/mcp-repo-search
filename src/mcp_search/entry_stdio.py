from __future__ import annotations

import sys
from pathlib import Path

# Ensure `mcp_search` package imports work even when this file is executed
# as a standalone script by the FastMCP CLI.
SRC_DIR = str(Path(__file__).resolve().parents[1])
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from mcp_search.app import create_mcp

mcp = create_mcp("WorkspaceSearchServer-stdio")

