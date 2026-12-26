import os
import sys
from unittest.mock import MagicMock

import pytest
from qdrant_client import QdrantClient, models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_chunk_needs_next_continuation_cases():
    from core.search import chunk_needs_next_continuation

    stub = (
        "[Document: report.pdf | Section: Document Body | Page: 16]\n\n"
        "Besides the following amount has been withdrawn towards OAP.\n"
        "Month Amount"
    )
    assert chunk_needs_next_continuation(stub, "prose") is True

    unclosed_table = (
        "[Document: report.pdf | Section: Document Body | Page: 18]\n\n"
        "2010-11 CORPORATION BANK | 194A BBNC00159F 323340.00 32334.00\n"
        "2011-12 ALLAHABAD BANK | 194A BBNA00264F 5031440.00 503144.00\n"
        "2015-16 CONSTRUCTION CORP | 194A BBNN00918B 87103.00 8710.00\n"
        "19\nScanned by CamScanner"
    )
    assert chunk_needs_next_continuation(unclosed_table, "prose") is True

    closed_table = (
        "[Document: report.pdf | Section: Document Body | Page: 19]\n\n"
        "2016-17 STATE BANK | 194A BBNS01293F 430837.00 86169.00\n"
        "VFS GLOBAL | 194C MUMC14038 300000.00 6000.00\n"
        "TOTAL 7681716.00 711605.00"
    )
    assert chunk_needs_next_continuation(closed_table, "prose") is False

    normal_prose = (
        "[Document: report.pdf | Section: Document Body | Page: 3]\n\n"
        "The corporation maintains all statutory registers properly."
    )
    assert chunk_needs_next_continuation(normal_prose, "prose") is False
    assert chunk_needs_next_continuation(stub, "document_card") is False


def test_is_table_continuation_chunk_validation():
    from core.search import is_table_continuation_chunk

    cont_text = (
        "[Document: report.pdf | Section: Document Body | Page: 19]\n\n"
        "2016-17 STATE BANK OF INDIA OLD TOWN 194A | 430837 | 86169\n"
        "VFS GLOBAL SERVICES PVT LTD | 194C | 300000 | 6000\n"
        "TOTAL 7681716.00 711605.00"
    )
    assert is_table_continuation_chunk(cont_text) is True

    month_cont = (
        "[Document: report.pdf | Section: Document Body | Page: 16]\n\n"
        "Disbursement schedule details.\nMonth Amount\nAPR-17 | 5419500"
    )
    assert is_table_continuation_chunk(month_cont) is True

    new_obs = (
        "[Document: report.pdf | Section: Document Body | Page: 20]\n\n"
        "Observation#22: Legal Department\nFiles could not be produced."
    )
    assert is_table_continuation_chunk(new_obs) is False


def _make_memory_qdrant(docs):
    qc = QdrantClient(":memory:")
    qc.create_collection(
        collection_name="audit_documents",
        vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
    )
    pts = [
        models.PointStruct(
            id=i + 1,
            vector=[0.1, 0.2, 0.3, 0.4],
            payload=d,
        )
        for i, d in enumerate(docs)
    ]
    qc.upsert("audit_documents", pts)
    return qc


def test_rag_agent_inserts_cross_page_continuation_adjacent(monkeypatch: pytest.MonkeyPatch):
    import core.search as search_mod
    import core.agent_graph as agent_graph

    p18 = {
        "doc_id": "docA",
        "source_file": "docA.pdf",
        "page": 18,
        "chunk_index": 32,
        "chunk_id": "cid-p18",
        "group_id": "g18",
        "source_type": "prose",
        "text": (
            "[Document: docA.pdf | Section: Body | Page: 18]\n\n"
            "2011-12 ALLAHABAD BANK | 194A 5031440.00 503144.00\n"
            "2015-16 CORP BANK | 194A 87103.00 8710.00\n19"
        ),
    }
    p19 = {
        "doc_id": "docA",
        "source_file": "docA.pdf",
        "page": 19,
        "chunk_index": 33,
        "chunk_id": "cid-p19",
        "group_id": "g19",
        "source_type": "prose",
        "text": (
            "[Document: docA.pdf | Section: Body | Page: 19]\n\n"
            "2016-17 SBI | 194A | 430837 | 86169\n"
            "TOTAL 7681716.00 711605.00"
        ),
    }
    noise = {
        "doc_id": "docA",
        "source_file": "docA.pdf",
        "page": 6,
        "chunk_index": 9,
        "chunk_id": "cid-noise",
        "group_id": "g6",
        "source_type": "prose",
        "text": "[Document: docA.pdf | Section: Body | Page: 6]\n\nUnrelated text.",
    }
    qc = _make_memory_qdrant([p18, p19, noise])
    monkeypatch.setattr(search_mod, "client", qc)
    monkeypatch.setattr(search_mod, "collection_name", "audit_documents")

    pts_map = {p.payload["chunk_id"]: p for p in qc.scroll("audit_documents", limit=10, with_payload=True)[0]}

    def _fake_fetch(task, q):
        return {
            "candidates": [(pts_map["cid-p18"], 0.8)],
            "reranked_top": [(pts_map["cid-p18"], 0.6), (pts_map["cid-noise"], -3.5)],
            "reranked_direct": [(pts_map["cid-p18"], 0.6), (pts_map["cid-noise"], -3.5)],
            "added_siblings": [],
            "reranker_kind": "bge",
            "protected": [],
        }

    monkeypatch.setattr(agent_graph, "fetch_subtask_candidates", _fake_fetch)
    monkeypatch.setattr(agent_graph, "synthesize_answer", lambda q, chunks, doc_catalog=None: "Answer [1]")

    res = agent_graph.rag_agent_node({
        "question": "What is total unclaimed TDS?",
        "resolved_query": "What is total unclaimed TDS?",
        "doc_catalog": [],
        "execution_plan": {"is_multi_hop": False, "sub_tasks": [{"task_id": 1, "target_doc_ids": ["docA"], "sub_query": "q"}]},
        "logs": [],
    })
    cids = [(it[0].payload or {}).get("chunk_id") for it in res["retrieved_chunks"]]
    assert cids == ["cid-p18", "cid-p19", "cid-noise"]


def test_rag_agent_relocates_displaced_same_page_continuation(monkeypatch: pytest.MonkeyPatch):
    import core.search as search_mod
    import core.agent_graph as agent_graph

    p16_a = {
        "doc_id": "docA",
        "source_file": "docA.pdf",
        "page": 16,
        "chunk_index": 28,
        "chunk_id": "cid-p16a",
        "group_id": "g16a",
        "source_type": "prose",
        "text": "[Document: docA.pdf | Section: Body | Page: 16]\n\nOAP withdrawal:\nMonth Amount",
    }
    p16_b = {
        "doc_id": "docA",
        "source_file": "docA.pdf",
        "page": 16,
        "chunk_index": 29,
        "chunk_id": "cid-p16b",
        "group_id": "g16b",
        "source_type": "prose",
        "text": "[Document: docA.pdf | Section: Body | Page: 16]\n\nAPR-17 | 5419500\nMAY-17 | 5400900\nTotal 16241800",
    }
    noise = {
        "doc_id": "docA",
        "source_file": "docA.pdf",
        "page": 6,
        "chunk_index": 9,
        "chunk_id": "cid-noise",
        "group_id": "g6",
        "source_type": "prose",
        "text": "[Document: docA.pdf | Section: Body | Page: 6]\n\nUnrelated text.",
    }
    qc = _make_memory_qdrant([p16_a, p16_b, noise])
    monkeypatch.setattr(search_mod, "client", qc)
    monkeypatch.setattr(search_mod, "collection_name", "audit_documents")
    pts_map = {p.payload["chunk_id"]: p for p in qc.scroll("audit_documents", limit=10, with_payload=True)[0]}

    def _fake_fetch(task, q):
        # p16_b is displaced behind noise with negative BGE score <= 0
        ordered = [(pts_map["cid-p16a"], -4.3), (pts_map["cid-noise"], -4.5), (pts_map["cid-p16b"], -4.9)]
        return {
            "candidates": ordered,
            "reranked_top": ordered,
            "reranked_direct": ordered,
            "added_siblings": [],
            "reranker_kind": "bge",
            "protected": [],
        }

    monkeypatch.setattr(agent_graph, "fetch_subtask_candidates", _fake_fetch)
    monkeypatch.setattr(agent_graph, "synthesize_answer", lambda q, chunks, doc_catalog=None: "Answer [2]")

    res = agent_graph.rag_agent_node({
        "question": "Pension withdrawn in May 2017?",
        "resolved_query": "Pension withdrawn in May 2017?",
        "doc_catalog": [],
        "execution_plan": {"is_multi_hop": False, "sub_tasks": [{"task_id": 1, "target_doc_ids": ["docA"], "sub_query": "q"}]},
        "logs": [],
    })
    cids = [(it[0].payload or {}).get("chunk_id") for it in res["retrieved_chunks"]]
    assert cids == ["cid-p16a", "cid-p16b", "cid-noise"]


def test_synthesizer_token_budget_and_unicode_hyphen_normalization(monkeypatch: pytest.MonkeyPatch):
    import core.synthesizer as synth_mod

    monkeypatch.setenv("GROQ_API_KEY", "dummy-key")
    monkeypatch.setenv("GROQ_MAX_COMPLETION_TOKENS", "1500")

    captured_prompts = []

    class _FakeResp:
        def __init__(self, text):
            msg = MagicMock()
            msg.content = text
            choice = MagicMock()
            choice.message = msg
            choice.finish_reason = "stop"
            self.choices = [choice]
            self.usage = MagicMock(prompt_tokens=5000, completion_tokens=20, completion_tokens_details=None)

    class _FakeGroqClient:
        def __init__(self, api_key=None):
            self.chat = MagicMock()
            self.chat.completions = MagicMock()
            self.chat.completions.create = self._create

        def _create(self, **kwargs):
            captured_prompts.append(kwargs["messages"][0]["content"])
            return _FakeResp("Date 01\u201107\u20112017 and Cash\u2011Book [1]")

    import groq
    monkeypatch.setattr(groq, "Groq", _FakeGroqClient)

    big_chunks = []
    for i in range(12):
        pt = MagicMock()
        pt.payload = {
            "chunk_id": f"cid-{i}",
            "doc_name": "report.pdf",
            "entity_name": "Org",
            "fiscal_year": "2017",
            "page": i + 1,
            "text": ("word " * 450),
        }
        big_chunks.append((pt, 1.0))

    out = synth_mod.synthesize_answer("What are the chart of accounts codes?", big_chunks)
    assert "01-07-2017" in out
    assert "Cash-Book" in out
    assert "\u2011" not in out

    # Total request tokens (prompt + 1500 completion) must stay under 7000
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    prompt_toks = len(enc.encode(captured_prompts[0]))
    assert prompt_toks + 1500 <= 7000

    # Gemini path also normalizes U+2011
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    fake_gem = MagicMock()
    fake_gem.models.generate_content.return_value = MagicMock(text="Cash\u2011Book [1]")
    monkeypatch.setattr(synth_mod, "client", fake_gem)
    out_gem = synth_mod.synthesize_answer("What books?", big_chunks[:1])
    assert "Cash-Book" in out_gem
    assert "\u2011" not in out_gem
