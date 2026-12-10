from src.rag.cache import EmbeddingCache, sha256_text


def test_sha256_text_is_deterministic():
    assert sha256_text("abc") == sha256_text("abc") != sha256_text("abd")


def test_cache_only_embeds_missing_texts(tmp_path):
    calls = []

    def fake_embed(texts, task_type):
        calls.append(list(texts))
        return [[float(len(t))] for t in texts]

    cache = EmbeddingCache(tmp_path / "emb.sqlite")
    first = cache.embed(["alpha", "beta"], "RETRIEVAL_DOCUMENT", fake_embed)
    second = cache.embed(["alpha", "gamma"], "RETRIEVAL_DOCUMENT", fake_embed)
    cache.close()

    assert first == [[5.0], [4.0]]
    assert second == [[5.0], [5.0]]
    assert calls == [["alpha", "beta"], ["gamma"]]  # "alpha" served from cache


def test_cache_keys_include_task_type(tmp_path):
    cache = EmbeddingCache(tmp_path / "emb.sqlite")
    assert cache.key("x", "RETRIEVAL_QUERY") != cache.key("x", "RETRIEVAL_DOCUMENT")
    cache.close()