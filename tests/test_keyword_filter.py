import sys
from unittest.mock import patch

from qdrant_client import QdrantClient, models

import core.search as search_mod


def _make_in_memory_collection():
    qc = QdrantClient(":memory:")
    qc.create_collection(
        collection_name="audit_documents",
        vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
    )
    qc.upsert(
        "audit_documents",
        [
            models.PointStruct(
                id="11111111-1111-1111-1111-111111111111",
                vector=[1.0, 0.0, 0.0, 0.0],
                payload={
                    "doc_id": "report_alpha",
                    "source_file": "report_alpha.pdf",
                    "text": "disputed excise duty before supreme court is 68 crore",
                    "page": 15,
                },
            ),
            models.PointStruct(
                id="22222222-2222-2222-2222-222222222222",
                vector=[0.0, 1.0, 0.0, 0.0],
                payload={
                    "doc_id": "report_alpha",
                    "source_file": "report_alpha.pdf",
                    "text": "general accounting policies and basis of preparation",
                    "page": 2,
                },
            ),
            models.PointStruct(
                id="33333333-3333-3333-3333-333333333333",
                vector=[1.0, 0.0, 0.0, 0.0],
                payload={
                    "doc_id": "report_beta",
                    "source_file": "report_beta.pdf",
                    "text": "excise duty supreme court distractor in another document",
                    "page": 9,
                },
            ),
        ],
    )
    return qc


def test_keyword_search_document_filter_matches_doc_id_or_source_file(monkeypatch):
    qc = _make_in_memory_collection()
    monkeypatch.setattr(search_mod, "client", qc)
    monkeypatch.setattr(search_mod, "collection_name", "audit_documents")

    hits_str = search_mod.keyword_search(
        "excise duty supreme court",
        limit=5,
        document_filter="report_alpha",
    )
    assert len(hits_str) == 1
    assert hits_str[0].payload["doc_id"] == "report_alpha"
    assert hits_str[0].payload["page"] == 15

    hits_list = search_mod.keyword_search(
        "excise duty supreme court",
        limit=5,
        document_filter=["report_alpha"],
    )
    assert len(hits_list) == 1
    assert hits_list[0].id == hits_str[0].id

    hits_by_filename = search_mod.keyword_search(
        "excise duty supreme court",
        limit=5,
        document_filter="report_alpha.pdf",
    )
    assert len(hits_by_filename) == 1
    assert hits_by_filename[0].id == hits_str[0].id


def test_keyword_search_passes_nested_filter_in_must():
    captured_filters = []

    def fake_scroll(**kwargs):
        captured_filters.append(kwargs["scroll_filter"])
        return ([], None)

    with patch.object(search_mod.client, "scroll", side_effect=fake_scroll):
        search_mod.keyword_search("audit report", limit=5, document_filter=["doc_1"])

    assert len(captured_filters) == 1
    sf = captured_filters[0]
    assert sf.must is not None and len(sf.must) == 1
    assert isinstance(sf.must[0], models.Filter)
    keys_in_disjunction = {c.key for c in sf.must[0].should}
    assert keys_in_disjunction == {"doc_id", "source_file"}
    assert sf.should is not None and len(sf.should) >= 1


def test_hybrid_search_defaults_to_explicit_vector_only(monkeypatch):
    qc = _make_in_memory_collection()
    monkeypatch.setattr(search_mod, "client", qc)
    monkeypatch.setattr(search_mod, "collection_name", "audit_documents")
    monkeypatch.delenv("RETRIEVAL_MODE", raising=False)

    class StubEmb:
        def embed_query(self, text):
            return [1.0, 0.0, 0.0, 0.0]

    monkeypatch.setattr(search_mod, "get_embedding_model", lambda: StubEmb())
    keyword_calls = []
    monkeypatch.setattr(
        search_mod,
        "keyword_search",
        lambda *a, **kw: keyword_calls.append((a, kw)) or [],
    )

    res = search_mod.hybrid_search("excise duty", limit=2, document_filter="report_alpha")
    assert keyword_calls == []
    assert [pt.payload["page"] for pt, _ in res] == [15, 2]
    assert all(pt.payload["doc_id"] == "report_alpha" for pt, _ in res)


def test_hybrid_search_opt_in_mode_calls_keyword_search(monkeypatch):
    qc = _make_in_memory_collection()
    monkeypatch.setattr(search_mod, "client", qc)
    monkeypatch.setattr(search_mod, "collection_name", "audit_documents")
    monkeypatch.setenv("RETRIEVAL_MODE", "hybrid")

    class StubEmb:
        def embed_query(self, text):
            return [0.0, 1.0, 0.0, 0.0]

    monkeypatch.setattr(search_mod, "get_embedding_model", lambda: StubEmb())
    res = search_mod.hybrid_search("excise duty supreme court", limit=2, document_filter="report_alpha")
    assert [pt.payload["page"] for pt, _ in res] == [15, 2]

