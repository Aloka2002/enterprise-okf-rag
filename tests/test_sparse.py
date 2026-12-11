from src.rag.sparse import document_sparse_vector, query_sparse_vector, token_id, tokenize


def test_tokenize_keeps_numbers_and_drops_stopwords():
    assert tokenize("What is the Q4 2026 EBITDA of £118.2 Million?") == [
        "q4", "2026", "ebitda", "118.2", "million"
    ]


def test_token_ids_are_stable():
    assert token_id("ebitda") == 620469263  # crc32: same on every machine


def test_document_vector_weights_repeated_terms_higher():
    v = document_sparse_vector("liability liability cap")
    w = dict(zip(v.indices, v.values))
    assert w[token_id("liability")] > w[token_id("cap")]


def test_query_vector_is_binary_and_deduplicated():
    v = query_sparse_vector("cap cap liability")
    assert sorted(v.values) == [1.0, 1.0] and len(v.indices) == 2