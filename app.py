"""ModelScope Studio / Open-Source Hosting Entrypoint for PIT-StockAgent Workbench.

Deploy directly with 1 command from repo root:
    uvicorn app:app --host 0.0.0.0 --port 7860
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from pit_stock_agent.web_app import app  # noqa: E402, F401

if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run("app:app", host="0.0.0.0", port=port)
