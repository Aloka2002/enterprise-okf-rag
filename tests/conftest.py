import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

load_dotenv()

QDRANT_DB = Path(__file__).resolve().parents[1] / "data" / "qdrant_db"


def pytest_collection_modifyitems(config, items):
    """Skip Qdrant/Gemini tests cleanly when the key or the ingested DB is missing."""
    reason = None
    if not os.getenv("GEMINI_API_KEY"):
        reason = "GEMINI_API_KEY not set"
    elif not QDRANT_DB.exists():
        reason = "Qdrant DB missing - run: python src/rag/ingest.py"
    if reason:
        skip = pytest.mark.skip(reason=reason)
        for item in items:
            if "integration" in item.keywords:
                item.add_marker(skip)