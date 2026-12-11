"""SHA-256 content hashing and a local embedding cache (SQLite).

Re-embedding text that has not changed wastes API quota and time, so every
embedding is stored under sha256(model | task_type | text).
"""
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Callable, List, Optional

from src.rag.store import EMBED_MODEL, PROJECT_ROOT

CACHE_PATH = PROJECT_ROOT / "data" / "cache" / "embeddings.sqlite"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class EmbeddingCache:
    def __init__(self, path: Path = CACHE_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec TEXT NOT NULL)")
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(text: str, task_type: str) -> str:
        return sha256_text(f"{EMBED_MODEL}|{task_type}|{text}")

    def get(self, text: str, task_type: str) -> Optional[List[float]]:
        row = self.conn.execute(
            "SELECT vec FROM emb WHERE key = ?", (self.key(text, task_type),)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def put_many(self, texts: List[str], vectors: List[List[float]], task_type: str) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO emb (key, vec) VALUES (?, ?)",
            [(self.key(t, task_type), json.dumps(v)) for t, v in zip(texts, vectors)],
        )
        self.conn.commit()

    def embed(
        self,
        texts: List[str],
        task_type: str,
        embed_fn: Callable[[List[str], str], List[List[float]]],
    ) -> List[List[float]]:
        """Return vectors for texts, calling embed_fn only for cache misses."""
        cached = [self.get(t, task_type) for t in texts]
        missing = [i for i, v in enumerate(cached) if v is None]
        self.hits += len(texts) - len(missing)
        self.misses += len(missing)
        if missing:
            new = embed_fn([texts[i] for i in missing], task_type)
            self.put_many([texts[i] for i in missing], new, task_type)
            for i, v in zip(missing, new):
                cached[i] = v
        return cached

    def close(self) -> None:
        self.conn.close()