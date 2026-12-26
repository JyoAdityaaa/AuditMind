from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import core.search as search_mod
import main as main_mod


class _RecordingQdrantClient:
    def __init__(self, *args, **kwargs):
        self.deleted = []
        self.created = []
        self.indexes = []

    def get_collections(self):
        return SimpleNamespace(
            collections=[
                SimpleNamespace(name=main_mod.QDRANT_COLLECTION),
                SimpleNamespace(name=main_mod.CACHE_COLLECTION),
            ]
        )

    def get_collection(self, collection_name):
        return SimpleNamespace(payload_schema={})

    def delete_collection(self, collection_name):
        self.deleted.append(collection_name)

    def create_collection(self, collection_name, vectors_config=None):
        self.created.append(collection_name)

    def create_payload_index(self, collection_name, field_name, field_schema=None):
        self.indexes.append((collection_name, field_name, field_schema))


def test_ensure_payload_indexes_creates_all_doc_and_text_indexes():
    fake_qc = _RecordingQdrantClient()
    search_mod.ensure_payload_indexes(fake_qc, target_collection="test_docs_col")

    created_fields = {f: s for c, f, s in fake_qc.indexes if c == "test_docs_col"}
    expected_keywords = {
        "doc_id", "doc_name", "source_file", "source_type",
        "report_type", "group_id", "ingest_job_id",
    }
    for k in expected_keywords:
        assert created_fields.get(k) == "keyword", f"Missing keyword index for {k}"
    assert created_fields.get("page") == "integer"
    assert getattr(created_fields.get("text"), "lowercase", None) is True


def test_clear_all_recreates_all_search_and_cache_indexes(monkeypatch):
    recorder = _RecordingQdrantClient()

    monkeypatch.setattr(main_mod, "QdrantClient", lambda *a, **kw: recorder)
    monkeypatch.setattr(main_mod, "invalidate_catalog_cache", lambda: None)
    monkeypatch.setattr(main_mod, "_log_user_action", lambda *a, **kw: None)
    monkeypatch.setattr("core.state_store.clear_all_history", lambda: None)
    monkeypatch.setattr(main_mod, "check_api_key", lambda key: key == "test-admin-key")

    client = TestClient(main_mod.app)
    resp = client.delete("/documents", headers={"X-API-Key": "test-admin-key"})
    assert resp.status_code == 200

    assert set(recorder.deleted) == {main_mod.QDRANT_COLLECTION, main_mod.CACHE_COLLECTION}
    assert set(recorder.created) == {main_mod.QDRANT_COLLECTION, main_mod.CACHE_COLLECTION}

    doc_fields = {f for c, f, _ in recorder.indexes if c == main_mod.QDRANT_COLLECTION}
    assert doc_fields == {
        "doc_id", "doc_name", "source_file", "source_type",
        "report_type", "group_id", "ingest_job_id", "page", "text",
    }
    cache_fields = {f for c, f, _ in recorder.indexes if c == main_mod.CACHE_COLLECTION}
    assert cache_fields == {"document_filter"}
