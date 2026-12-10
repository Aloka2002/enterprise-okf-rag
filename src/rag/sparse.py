"""BM25-style sparse vectors for keyword search in Qdrant.

Each document chunk becomes {token_id: BM25 term weight}. Qdrant applies the
IDF part itself (Modifier.IDF on the collection), so together they give BM25
scoring without any extra model or service.
"""
import re
import zlib
from collections import Counter
from typing import Dict, List

from qdrant_client.models import SparseVector

K1 = 1.2           # term-frequency saturation
B = 0.75           # length normalisation
AVG_DOC_LEN = 256  # fixed average chunk length in tokens

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was",
    "were", "what", "when", "which", "who", "will", "with", "how", "does", "do",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.%][a-z0-9]+)*")


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def token_id(token: str) -> int:
    """Stable across runs and machines (unlike Python's built-in hash)."""
    return zlib.crc32(token.encode("utf-8"))


def _to_sparse(weights: Dict[int, float]) -> SparseVector:
    ids = sorted(weights)
    return SparseVector(indices=ids, values=[weights[i] for i in ids])


def document_sparse_vector(text: str) -> SparseVector:
    tokens = tokenize(text)
    doc_len = len(tokens) or 1
    counts = Counter(token_id(t) for t in tokens)
    norm = K1 * (1 - B + B * doc_len / AVG_DOC_LEN)
    return _to_sparse({tid: tf * (K1 + 1) / (tf + norm) for tid, tf in counts.items()})


def query_sparse_vector(text: str) -> SparseVector:
    return _to_sparse({token_id(t): 1.0 for t in set(tokenize(text))})