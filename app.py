"""Vercel entrypoint for the FastAPI service.

Vercel looks for a top-level ``app`` ASGI instance at the service root.
The real application lives in the src-layout package
(``src/rag_project/api/main.py``), so this shim puts ``src/`` on the path
and re-exports it. Local development also works: ``uv run rag-api``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from rag_project.api.main import app  # noqa: E402

__all__ = ["app"]
