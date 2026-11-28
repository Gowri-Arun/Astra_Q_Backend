from types import SimpleNamespace

from rag_pipeline.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion


def _result(chunk_id, source="doc.pdf", text="text"):
    return {"id": chunk_id, "source": source, "text": text, "score": 1.0}


def test_rrf_sums_shared_chunk_contributions():
    results = reciprocal_rank_fusion([[_result("shared")], [_result("shared")]], k=60)

    assert results[0]["id"] == "shared"
    assert results[0]["rrf_score"] == 2 / 61
    assert results[0]["dense_rank"] == 1
    assert results[0]["bm25_rank"] == 1


def test_rrf_keeps_distinct_chunks_from_same_source_and_ignores_duplicates():
    results = reciprocal_rank_fusion(
        [[_result("one", text="first"), _result("one", text="first"), _result("two", text="second")]],
        k=1,
    )

    assert [result["id"] for result in results] == ["one", "two"]
    assert results[0]["rrf_score"] == 1 / 2
    assert results[1]["rrf_score"] == 1 / 4


def test_hybrid_uses_shared_content_identity_and_keeps_sibling_chunks(monkeypatch):
    first = SimpleNamespace(page_content="first chunk", metadata={"source": "same.pdf"})
    second = SimpleNamespace(page_content="second chunk", metadata={"source": "same.pdf"})
    vectorstore = SimpleNamespace(
        similarity_search_with_score=lambda query, k: [(first, 0.1), (second, 0.2)],
        docstore=SimpleNamespace(_dict={"first-id": first, "second-id": second}),
    )
    sparse = [
        _result("first-id", "same.pdf", "first chunk"),
        _result("second-id", "same.pdf", "second chunk"),
    ]

    monkeypatch.setattr("rag_pipeline.retrieve._get_vectorstore", lambda: vectorstore)
    monkeypatch.setattr("rag_pipeline.bm25_retriever.bm25_search", lambda query, k: sparse)

    results = HybridRetriever().search("query", k=2)

    assert [result["id"] for result in results] == [item["id"] for item in sparse]
    assert all(result["dense_rank"] is not None for result in results)
    assert all(result["bm25_rank"] is not None for result in results)


def test_hybrid_handles_one_empty_ranking(monkeypatch):
    vectorstore = SimpleNamespace(similarity_search_with_score=lambda query, k: [], docstore=SimpleNamespace(_dict={}))
    sparse = [_result("sparse")]

    monkeypatch.setattr("rag_pipeline.retrieve._get_vectorstore", lambda: vectorstore)
    monkeypatch.setattr("rag_pipeline.bm25_retriever.bm25_search", lambda query, k: sparse)

    results = HybridRetriever().search("query", k=1)

    assert [result["id"] for result in results] == ["sparse"]
    assert results[0]["dense_rank"] is None
    assert results[0]["bm25_rank"] == 1
