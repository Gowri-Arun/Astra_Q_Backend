from types import SimpleNamespace

from rag_pipeline import retrieve


class FakeRetriever:
    def __init__(self, documents):
        self.documents = documents
        self.calls = []

    def invoke(self, query):
        self.calls.append(query)
        return self.documents


class FakeModel:
    def __init__(self):
        self.prompts = []

    def generate_content(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(text="generated answer")


def _doc(content, source):
    return SimpleNamespace(page_content=content, metadata={"source": source})


def test_run_rag_pipeline_retrieves_once_and_aligns_sources(monkeypatch):
    docs = [_doc("SST content", "sst.pdf"), _doc("INSAT content", "insat.pdf")]
    retriever = FakeRetriever(docs)
    captured = {}

    monkeypatch.setattr(retrieve, "_get_retriever", lambda: retriever)
    monkeypatch.setattr(retrieve, "_get_gemini_models", lambda: ["test-model"])

    def fake_rag_qa(*args, **kwargs):
        captured.update(kwargs)
        kwargs["used_docs_out"][:] = kwargs["retrieved_docs"]
        return "generated answer"

    monkeypatch.setattr(retrieve, "rag_qa", fake_rag_qa)

    result = retrieve.run_rag_pipeline("Question", history=[{"role": "user", "content": "Earlier context"}], use_fallback=False)

    assert retriever.calls == ["User: Earlier context\n\nUser's current question: Question"]
    assert captured["retrieved_docs"] == docs
    assert [source["source"] for source in result["sources"]] == ["sst.pdf", "insat.pdf"]


def test_rag_qa_reuses_supplied_documents_and_forwards_hindi_locale(monkeypatch):
    docs = [_doc("Known source content", "known.pdf")]
    model = FakeModel()

    monkeypatch.setattr(retrieve, "_create_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(retrieve, "_get_vectorstore", lambda: SimpleNamespace(docstore=SimpleNamespace(_dict={})))
    monkeypatch.setattr(retrieve, "_get_retriever", lambda: (_ for _ in ()).throw(AssertionError("second retrieval")))

    answer = retrieve.rag_qa("Question", model_name="test-model", use_fallback=False, locale="hi", retrieved_docs=docs)

    assert answer == "generated answer"
    assert "Known source content" in model.prompts[0]
    assert "MUST write your entire response in Hindi" in model.prompts[0]


def test_keyword_fallback_updates_generation_context_and_citations(monkeypatch):
    semantic_doc = _doc("Unrelated", "semantic.pdf")
    keyword_doc = _doc("SAPHIR measures rainfall", "keyword.pdf")
    retriever = FakeRetriever([semantic_doc])
    model = FakeModel()
    vectorstore = SimpleNamespace(docstore=SimpleNamespace(_dict={"1": keyword_doc}))

    monkeypatch.setattr(retrieve, "_get_retriever", lambda: retriever)
    monkeypatch.setattr(retrieve, "_get_gemini_models", lambda: ["test-model"])
    monkeypatch.setattr(retrieve, "_create_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(retrieve, "_get_vectorstore", lambda: vectorstore)

    result = retrieve.run_rag_pipeline("Question", fallback_keyword="SAPHIR")

    assert result["sources"] == [{"source": "keyword.pdf", "content_preview": "SAPHIR measures rainfall"}]
    assert "SAPHIR measures rainfall" in model.prompts[0]


def test_quota_fallback_keeps_sources_from_supplied_context(monkeypatch):
    docs = [_doc("Retrieved source content", "source.pdf")]
    retriever = FakeRetriever(docs)

    monkeypatch.setattr(retrieve, "_get_retriever", lambda: retriever)
    monkeypatch.setattr(retrieve, "_get_gemini_models", lambda: ["first", "second"])

    def quota_error(*args, **kwargs):
        kwargs["used_docs_out"][:] = kwargs["retrieved_docs"]
        raise retrieve.GeminiQuotaError("quota")

    monkeypatch.setattr(retrieve, "rag_qa", quota_error)

    result = retrieve.run_rag_pipeline("Question", use_fallback=False)

    assert result["error"] == "gemini_quota_exhausted"
    assert result["sources"][0]["source"] == "source.pdf"
    assert "Retrieved source content" in result["answer"]
