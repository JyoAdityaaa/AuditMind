"""
tests/test_rerank_selector.py — Tests for RERANKER_MODEL selection, MiniLM rules,
loaded-model fallback behavior, confidence 'unscored' + human-note cache rule,
and BGE parity.

All tests run strictly offline without LLM calls or writes to production DB/logs/Qdrant.
"""

import inspect
import logging
import os
import socket
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest

# Configure NullHandler before core/main imports so tests never write logs/auditmind.log
logging.basicConfig(handlers=[logging.NullHandler()], level=logging.INFO, force=True)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Set safe offline defaults before importing core modules
_IMPORT_ENV_DEFAULTS = {
    "TESTING": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "QDRANT_URL": "http://localhost:6333",
    "QDRANT_API_KEY": "test-key",
    "GROQ_API_KEY": "test-groq-key",
}
_PRE_IMPORT_ENV: Dict[str, Optional[str]] = {}
for _k, _v in _IMPORT_ENV_DEFAULTS.items():
    if _k not in os.environ:
        _PRE_IMPORT_ENV[_k] = None
        os.environ[_k] = _v

import core.agent_graph as agent_graph_mod
import core.confidence as conf_mod
import core.rerank as rerank_mod
logging.getLogger("AuditMind").handlers = [logging.NullHandler()]
logging.getLogger("AuditMind").propagate = False

for _k, _orig in _PRE_IMPORT_ENV.items():
    if _orig is None:
        os.environ.pop(_k, None)


class _DummyPoint:
    def __init__(self, point_id: str, text: str, group_id: Optional[str] = None, page: int = 1):
        self.id = point_id
        self.payload = {
            "chunk_id": point_id,
            "text": text,
            "embed_text": text,
            "group_id": group_id,
            "page": page,
            "doc_id": "doc-1",
            "doc_name": "doc-1.pdf",
            "source_file": "doc-1.pdf",
            "source_type": "prose",
        }


@pytest.fixture(autouse=True)
def _isolate_reranker_singleton_and_network(monkeypatch: pytest.MonkeyPatch):
    """Reset reranker singleton state and block real network calls around each test."""
    orig_instance = rerank_mod._reranker_instance
    orig_kind = rerank_mod._loaded_reranker_kind
    rerank_mod._reranker_instance = None
    rerank_mod._loaded_reranker_kind = "bge"

    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex

    def _is_socketpair() -> bool:
        for fi in inspect.stack()[1:8]:
            if fi.function in ("socketpair", "_fallback_socketpair") and fi.filename.endswith("socket.py"):
                return True
        return False

    monkeypatch.setattr(
        socket.socket,
        "connect",
        lambda *a, **k: orig_connect(*a, **k) if _is_socketpair() else (_ for _ in ()).throw(OSError("Net blocked")),
    )
    monkeypatch.setattr(
        socket.socket,
        "connect_ex",
        lambda *a, **k: orig_connect_ex(*a, **k) if _is_socketpair() else (_ for _ in ()).throw(OSError("Net blocked")),
    )
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: (_ for _ in ()).throw(OSError("Net blocked")))
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: (_ for _ in ()).throw(OSError("Net blocked")))

    try:
        yield
    finally:
        rerank_mod._reranker_instance = orig_instance
        rerank_mod._loaded_reranker_kind = orig_kind


def _require_bge_local():
    bge_file = Path(ROOT) / "models" / "bge-reranker-base-onnx-int8" / "model_quantized.onnx"
    if not bge_file.exists():
        pytest.skip("Local BGE ONNX model files missing")


def _require_minilm_local():
    minilm_file = Path(ROOT) / "models" / rerank_mod.MINILM_DIR_NAME / rerank_mod.MINILM_SUBFOLDER / rerank_mod.MINILM_ONNX_FILE
    if not minilm_file.exists():
        pytest.skip("Local MiniLM ONNX model files missing")


# ── 1. Env setting selects the right model ───────────────────────────────────

def test_reranker_env_default_and_bge_selects_bge(monkeypatch: pytest.MonkeyPatch):
    _require_bge_local()
    monkeypatch.delenv("RERANKER_MODEL", raising=False)
    m_default = rerank_mod.get_reranker_model()
    assert isinstance(m_default, rerank_mod.ONNXCrossEncoder)
    assert m_default.model_kind == "bge"
    assert rerank_mod.get_active_reranker_kind() == "bge"

    rerank_mod._reranker_instance = None
    rerank_mod._loaded_reranker_kind = "bge"
    monkeypatch.setenv("RERANKER_MODEL", "  BGE ")
    m_bge = rerank_mod.get_reranker_model()
    assert m_bge.model_kind == "bge"
    assert rerank_mod.get_active_reranker_kind() == "bge"


def test_reranker_env_minilm_loads_minilm_onnx(monkeypatch: pytest.MonkeyPatch):
    _require_minilm_local()
    monkeypatch.setenv("RERANKER_MODEL", " MiniLM ")
    model = rerank_mod.get_reranker_model()
    assert isinstance(model, rerank_mod.ONNXCrossEncoder)
    assert model.model_kind == "minilm"
    assert rerank_mod.get_active_reranker_kind() == "minilm"

    sess_opts = model.model.model.get_session_options()
    assert sess_opts.intra_op_num_threads == 4
    assert sess_opts.inter_op_num_threads == 2
    assert sess_opts.enable_cpu_mem_arena is True
    assert sess_opts.enable_mem_pattern is True

    cands = [
        (_DummyPoint("p1", "Operating expenses for general administration."), 0.9),
        (_DummyPoint("p2", "CA. Sanjeet Patra is the audit signing partner."), 0.5),
    ]
    res = rerank_mod.rerank_candidates("Who is the audit partner?", cands, top_n=2)
    assert res.rerank_fallback is False
    assert res.reranker_kind == "minilm"
    assert res[0][0].id == "p2"


# ── 2. Fallback works & decisions follow LOADED model, not env setting ──────

def test_missing_minilm_files_logs_clear_message_and_uses_bge_downstream(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, capsys
):
    _require_bge_local()
    monkeypatch.setenv("RERANKER_MODEL", "minilm")
    monkeypatch.setattr(rerank_mod, "MINILM_DIR_NAME", "nonexistent-minilm-dir-for-test")

    caplog.set_level(logging.WARNING, logger="AuditMind")
    loaded = rerank_mod.get_reranker_model()
    out = capsys.readouterr().out

    # Loaded model is BGE despite RERANKER_MODEL=minilm
    assert isinstance(loaded, rerank_mod.ONNXCrossEncoder)
    assert loaded.model_kind == "bge"
    assert rerank_mod.get_active_reranker_kind() == "bge"
    assert "Falling back to BGE" in out
    assert "nonexistent-minilm-dir-for-test" in out
    assert any("Falling back to BGE" in rec.message for rec in caplog.records)

    # Downstream rule check: because LOADED model is BGE, margin filter STILL applies!
    class _SpreadScores:
        model_kind = "bge"
        def predict(self, pairs):
            return [10.0, 1.0, 0.5]  # #2 and #3 are > 8.0 below best_score

    monkeypatch.setattr(rerank_mod, "get_reranker_model", lambda: _SpreadScores())
    cands = [
        (_DummyPoint("c1", "top match"), 0.8),
        (_DummyPoint("c2", "second match"), 0.7),
        (_DummyPoint("c3", "third match"), 0.6),
    ]
    res = rerank_mod.rerank_candidates("test", cands, top_n=5)
    assert res.reranker_kind == "bge"
    assert len(res) == 1  # BGE margin=8.0 pruned c2 & c3 even though env said minilm!

    # Confidence follows loaded model ('bge'), NOT env ('minilm')
    conf = conf_mod.compute_confidence(
        answer="Revenue was INR 842 crore [1].",
        question="What was revenue?",
        citations_map={"1": {"text": "Revenue was 842 crore"}},
        scores=[4.0, 3.0],
        retrieval_status="success",
        cached=False,
        reranker_kind=res.reranker_kind,
    )
    assert conf["level"] == "high"

    # rag_agent_node also follows loaded model ('bge'), NOT env ('minilm')
    monkeypatch.setattr(agent_graph_mod, "hybrid_search", lambda *a, **k: cands)
    monkeypatch.setattr("core.search.fetch_siblings_by_group_id", lambda *a, **k: [])
    monkeypatch.setattr("core.search._qdrant_call", lambda fn, *a, **k: ([], None))
    monkeypatch.setattr(agent_graph_mod, "synthesize_answer", lambda q, chunks, doc_catalog=None: "Answer [c1].")
    rag_out = agent_graph_mod.rag_agent_node({
        "question": "test",
        "resolved_query": "test",
        "doc_catalog": [],
        "execution_plan": {
            "is_multi_hop": False,
            "sub_tasks": [{"task_id": 1, "target_doc_ids": ["doc-1"], "sub_query": "test"}],
        },
        "logs": [],
    })
    assert rag_out["reranker_kind"] == "bge"
    assert [p.id for p, _ in rag_out["retrieved_chunks"]] == ["c1"]


def test_corrupt_minilm_load_falls_back_to_bge(monkeypatch: pytest.MonkeyPatch, capsys):
    _require_bge_local()
    monkeypatch.setenv("RERANKER_MODEL", "minilm")
    orig_exists = os.path.exists

    def _fake_exists(p):
        sp = str(p)
        if rerank_mod.MINILM_DIR_NAME in sp and (
            sp.endswith(rerank_mod.MINILM_ONNX_FILE) or sp.endswith("config.json")
        ):
            return True
        return orig_exists(p)

    monkeypatch.setattr(os.path, "exists", _fake_exists)
    orig_cls = rerank_mod.ONNXCrossEncoder

    def _fail_minilm_only(model_dir, **kwargs):
        if kwargs.get("model_kind") == "minilm":
            raise RuntimeError("corrupt onnx weights")
        return orig_cls(model_dir, **kwargs)

    monkeypatch.setattr(rerank_mod, "ONNXCrossEncoder", _fail_minilm_only)
    loaded = rerank_mod.get_reranker_model()
    out = capsys.readouterr().out
    assert loaded.model_kind == "bge"
    assert rerank_mod.get_active_reranker_kind() == "bge"
    assert "falling back to BGE" in out


def test_unknown_reranker_env_falls_back_to_bge(monkeypatch: pytest.MonkeyPatch, capsys):
    _require_bge_local()
    monkeypatch.setenv("RERANKER_MODEL", "invalid_engine")
    loaded = rerank_mod.get_reranker_model()
    out = capsys.readouterr().out
    assert loaded.model_kind == "bge"
    assert rerank_mod.get_active_reranker_kind() == "bge"
    assert "Unknown RERANKER_MODEL" in out


# ── 3. Rule: Skip margin filter for MiniLM, keep for BGE ─────────────────────

def test_minilm_skips_margin_filter_and_keeps_top_n_while_bge_prunes(monkeypatch: pytest.MonkeyPatch):
    cands = [(_DummyPoint(f"p{i}", f"chunk {i}"), 1.0 / (i + 1)) for i in range(7)]
    spread_scores = [12.0, 2.0, 0.5, -3.0, -9.0, -18.0, -20.0]

    class _MockModel:
        def __init__(self, kind: str):
            self.model_kind = kind

        def predict(self, pairs):
            return list(spread_scores[: len(pairs)])

    # Active MiniLM -> keeps all top_n=5 regardless of >8.0 drop or <-15.0 floor
    minilm_mock = _MockModel("minilm")
    monkeypatch.setattr(rerank_mod, "get_reranker_model", lambda: minilm_mock)
    monkeypatch.setenv("RERANKER_MODEL", "bge")  # verify loaded model wins over env
    res_minilm = rerank_mod.rerank_candidates("query", cands, top_n=5)
    assert res_minilm.reranker_kind == "minilm"
    assert [p.id for p, _ in res_minilm] == ["p0", "p1", "p2", "p3", "p4"]

    # Active BGE -> margin=8.0 drops everything except p0, even if env says minilm
    bge_mock = _MockModel("bge")
    monkeypatch.setattr(rerank_mod, "get_reranker_model", lambda: bge_mock)
    monkeypatch.setenv("RERANKER_MODEL", "minilm")
    res_bge = rerank_mod.rerank_candidates("query", cands, top_n=5)
    assert res_bge.reranker_kind == "bge"
    assert [p.id for p, _ in res_bge] == ["p0"]


# ── 4. Rule: agent_graph separates reranked chunks vs siblings by origin ─────

def test_agent_graph_minilm_separates_siblings_by_origin_not_score_sign(monkeypatch: pytest.MonkeyPatch):
    """
    With MiniLM active, negative/zero reranked logits must stay in direct reranked
    slots (ahead of siblings), while added siblings stay in the sibling bucket.
    With BGE active, legacy score > 0 splitting stays intact.
    """
    direct_pts = [
        _DummyPoint("d1", "Reranked chunk 1 positive", group_id="g1"),
        _DummyPoint("d2", "Reranked chunk 2 negative score", group_id="g2"),
        _DummyPoint("d3", "Reranked chunk 3 zero score", group_id=None),
    ]
    sib_pt = _DummyPoint("s1", "Sibling chunk from group g1", group_id="g1")

    monkeypatch.setattr(agent_graph_mod, "hybrid_search", lambda *a, **k: [(p, 0.5) for p in direct_pts])
    monkeypatch.setattr("core.search.fetch_siblings_by_group_id", lambda *a, **k: [sib_pt])
    monkeypatch.setattr(
        "core.search._qdrant_call",
        lambda fn, *a, **k: ([], None),
    )

    class _ScoreAssigner:
        def __init__(self, kind: str):
            self.model_kind = kind

        def predict(self, pairs):
            # d1 -> +1.5, d2 -> -0.6 (valid MiniLM match < 0!), d3 -> -2.0
            return [1.5, -0.6, -2.0][: len(pairs)]

    # Patch fetch_subtask_candidates dependency rerank_candidates's model lookup
    # A) MiniLM active in multi-subtask mode where sibling filling & direct[:15] order matter
    rerank_mod._loaded_reranker_kind = "minilm"
    minilm_assigner = _ScoreAssigner("minilm")
    monkeypatch.setattr(rerank_mod, "get_reranker_model", lambda: minilm_assigner)

    # Create 2 sub-tasks: task1 has negative MiniLM reranked chunks; task2 fills 14 positive chunks
    # If bug existed (score > 0), d2 (-0.6) & d3 (-2.0) would become siblings and get dropped/reordered after s1 or truncated!
    call_idx = {"n": 0}
    task2_pts = [_DummyPoint(f"t2_{i}", f"Extra chunk {i}", group_id=None) for i in range(14)]

    def _multi_hybrid(sub_q, limit=30, document_filter=None):
        call_idx["n"] += 1
        if "part1" in sub_q:
            return [(p, 0.9) for p in direct_pts]
        return [(p, 0.9) for p in task2_pts]

    class _MultiAssigner:
        model_kind = "minilm"
        def predict(self, pairs):
            out = []
            for _, text in pairs:
                if "Extra chunk " in text:
                    idx_num = int(text.rsplit(" ", 1)[-1])
                    out.append(5.0 - 0.1 * idx_num)
                elif "positive" in text:
                    out.append(1.5)
                elif "negative score" in text:
                    out.append(-0.6)
                else:
                    out.append(-2.0)
            return out

    class _MultiAssignerBGE(_MultiAssigner):
        model_kind = "bge"

    monkeypatch.setattr(agent_graph_mod, "hybrid_search", _multi_hybrid)
    monkeypatch.setattr(rerank_mod, "get_reranker_model", lambda: _MultiAssigner())
    monkeypatch.setattr(agent_graph_mod, "synthesize_answer", lambda q, chunks, doc_catalog=None: "Answer [d2].")

    out_minilm = agent_graph_mod.rag_agent_node({
        "question": "compare part1 and part2",
        "resolved_query": "compare part1 and part2",
        "doc_catalog": [],
        "execution_plan": {
            "is_multi_hop": True,
            "sub_tasks": [
                {"task_id": 1, "target_doc_ids": ["doc-1"], "sub_query": "part1"},
                {"task_id": 2, "target_doc_ids": ["doc-1"], "sub_query": "part2"},
            ],
        },
        "logs": [],
    })
    assert out_minilm["reranker_kind"] == "minilm"
    ret_ids = [p.id for p, _ in out_minilm["retrieved_chunks"]]
    # Total direct = 3 (part1) + 5 (part2, top_n=5) = 8; d2 and d3 MUST appear BEFORE sibling s1!
    assert ret_ids.index("d2") < ret_ids.index("s1")
    assert ret_ids.index("d3") < ret_ids.index("s1")

    # Single sub-task origin separation check under MiniLM
    monkeypatch.setattr(agent_graph_mod, "hybrid_search", lambda *a, **k: [(p, 0.5) for p in direct_pts])
    monkeypatch.setattr(rerank_mod, "get_reranker_model", lambda: _ScoreAssigner("minilm"))
    sub_res_minilm = agent_graph_mod.fetch_subtask_candidates(
        {"task_id": 1, "target_doc_ids": ["doc-1"], "sub_query": "simple q"}, "simple q"
    )
    assert sub_res_minilm["reranker_kind"] == "minilm"
    assert [p.id for p, _ in sub_res_minilm["reranked_direct"]] == ["d1", "d2", "d3"]
    assert [p.id for p, _ in sub_res_minilm["added_siblings"]] == ["s1"]

    out_minilm_single = agent_graph_mod.rag_agent_node({
        "question": "simple q",
        "resolved_query": "simple q",
        "doc_catalog": [],
        "execution_plan": {
            "is_multi_hop": False,
            "sub_tasks": [{"task_id": 1, "target_doc_ids": ["doc-1"], "sub_query": "simple q"}],
        },
        "logs": [],
    })
    assert out_minilm_single["reranker_kind"] == "minilm"
    assert [p.id for p, _ in out_minilm_single["retrieved_chunks"]] == ["d1", "d2", "d3", "s1"]

    # Compare against BGE on the exact same helper: BGE still uses score > 0.0 (unchanged)
    rerank_mod._loaded_reranker_kind = "bge"
    monkeypatch.setattr(rerank_mod, "get_reranker_model", lambda: _ScoreAssigner("bge"))
    out_bge = agent_graph_mod.rag_agent_node({
        "question": "simple q",
        "resolved_query": "simple q",
        "doc_catalog": [],
        "execution_plan": {
            "is_multi_hop": False,
            "sub_tasks": [{"task_id": 1, "target_doc_ids": ["doc-1"], "sub_query": "simple q"}],
        },
        "logs": [],
    })
    assert out_bge["reranker_kind"] == "bge"
    # Single sub-task BGE: d1 (>0.0) is in direct, while d2 (-0.6), d3 (-2.0), s1 (0.0) are classified into siblings in order
    bge_ids = [p.id for p, _ in out_bge["retrieved_chunks"]]
    assert bge_ids == ["d1", "d2", "d3", "s1"]

    # Multi-subtask BGE contrast: BGE classifies d2/d3 (<=0.0) as siblings behind task2's positive chunks (unlike MiniLM!)
    rerank_mod._loaded_reranker_kind = "bge"
    monkeypatch.setattr(agent_graph_mod, "hybrid_search", _multi_hybrid)
    monkeypatch.setattr(rerank_mod, "get_reranker_model", lambda: _MultiAssignerBGE())
    out_bge_multi = agent_graph_mod.rag_agent_node({
        "question": "compare part1 and part2",
        "resolved_query": "compare part1 and part2",
        "doc_catalog": [],
        "execution_plan": {
            "is_multi_hop": True,
            "sub_tasks": [
                {"task_id": 1, "target_doc_ids": ["doc-1"], "sub_query": "part1"},
                {"task_id": 2, "target_doc_ids": ["doc-1"], "sub_query": "part2"},
            ],
        },
        "logs": [],
    })
    assert out_bge_multi["reranker_kind"] == "bge"
    bge_multi_ids = [p.id for p, _ in out_bge_multi["retrieved_chunks"]]
    assert bge_multi_ids.index("d2") > bge_multi_ids.index("t2_4")
    assert bge_multi_ids.index("d3") > bge_multi_ids.index("t2_4")


# ── 5. Rule: Confidence grounding + unscored + no_evidence + /ask /stream ────

def test_minilm_confidence_runs_grounding_checks_ignores_score_thresholds():
    # Grounded + cited with extreme negative/positive or missing scores -> always 'unscored'
    for test_scores in (None, [], [-10.0, -12.0], [9.8, 9.5]):
        res = conf_mod.compute_confidence(
            answer="Total payout was INR 1,340 crore on 31 March 2025 [1].",
            question="What was payout in Section 138?",
            citations_map={"1": {"text": "Payout totaled 1340 crore."}},
            scores=test_scores,
            retrieval_status="success",
            cached=False,
            reranker_kind="minilm",
        )
        assert res["level"] == "unscored", f"Expected unscored for scores={test_scores}, got {res}"
        assert res["score"] is None
        assert res["signals"]["top_score"] is None
        assert res["signals"]["cited_sources"] == 1
        assert res["signals"]["numbers_total"] == 1
        assert res["signals"]["numbers_ungrounded"] == []
        assert any("MiniLM" in r["text"] for r in res["reasons"])

    # Ungrounded number + cited, even with high scores or None -> 'low'
    for test_scores in ([9.8, 9.5], None):
        res_ungr = conf_mod.compute_confidence(
            answer="Total payout was INR 9999 crore [1].",
            question="What was payout?",
            citations_map={"1": {"text": "Total payout was 842 crore."}},
            scores=test_scores,
            retrieval_status="success",
            cached=False,
            reranker_kind="minilm",
        )
        assert res_ungr["level"] == "low"
        assert res_ungr["score"] is None
        assert "9999" in res_ungr["signals"]["numbers_ungrounded"]
        assert any("9999" in r["text"] and r["tone"] == "bad" for r in res_ungr["reasons"])

    # No citation + grounded number, even with high scores or None -> 'low'
    for test_scores in ([9.8, 9.5], None):
        res_nocit = conf_mod.compute_confidence(
            answer="Total payout was INR 842 crore.",
            question="What was payout?",
            citations_map={"1": {"text": "Total payout was 842 crore."}},
            scores=test_scores,
            retrieval_status="success",
            cached=False,
            reranker_kind="minilm",
        )
        assert res_nocit["level"] == "low"
        assert res_nocit["score"] is None
        assert res_nocit["signals"]["cited_sources"] == 0
        assert any("no citations" in r["text"].lower() and r["tone"] == "bad" for r in res_nocit["reasons"])

    # BGE parity guard on weak score (-6.0) and missing scores (None)
    res_bge_weak = conf_mod.compute_confidence(
        answer="Total payout was INR 842 crore [1].",
        question="What was payout?",
        citations_map={"1": {"text": "Total payout was 842 crore."}},
        scores=[-6.0, -7.0],
        retrieval_status="success",
        cached=False,
        reranker_kind="bge",
    )
    assert res_bge_weak["level"] == "low"
    assert res_bge_weak["score"] is not None

    res_bge_none = conf_mod.compute_confidence(
        answer="Total payout was INR 9999 crore.",
        question="What was payout?",
        citations_map={},
        scores=None,
        retrieval_status="success",
        cached=False,
        reranker_kind="bge",
    )
    assert res_bge_none["level"] == "unscored"


def test_minilm_confidence_unscored_preserves_no_evidence_and_requires_cache_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Refusal / no_candidates STILL returns no_evidence
    c_no_cand = conf_mod.compute_confidence(
        answer="I don't have relevant information.",
        question="What is X?",
        citations_map={},
        scores=[],
        retrieval_status="no_candidates",
        cached=False,
        reranker_kind="minilm",
    )
    assert c_no_cand["level"] == "no_evidence"

    # Cached STILL returns verified
    c_cached = conf_mod.compute_confidence(
        answer="Cached text",
        question="What is X?",
        citations_map={},
        scores=None,
        retrieval_status=None,
        cached=True,
        reranker_kind="minilm",
    )
    assert c_cached["level"] == "verified"

    # Integration check: /ask + /api/chat/stream (with & without reranker_kind in state)
    # + /cache/confirm using temp SQLite DB & no network/real DB writes.
    import asyncio
    import json
    import core.db as db_mod
    from fastapi import HTTPException
    from starlette.requests import Request

    orig_db_path = db_mod.get_db_path()
    db_file = str(tmp_path / "minilm_test.db")
    monkeypatch.setenv("AUDITMIND_DB_PATH", db_file)
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    db_mod.set_db_path(db_file)

    try:
        import main
        from core.state_store import get_pending

        assert hasattr(main, "get_active_reranker_kind")
        assert main.get_active_reranker_kind is rerank_mod.get_active_reranker_kind

        db_mod.set_db_path(db_file)
        db_mod.init_db()
        monkeypatch.setattr("core.state_store._LAST_PURGE_TS", 0.0, raising=False)
        monkeypatch.setattr(main, "get_embedding_model", lambda: object())
        monkeypatch.setattr(main, "check_cache", lambda *a, **k: (None, 0.0))
        saved_cache_calls = []
        monkeypatch.setattr(main, "save_to_cache", lambda *a, **k: saved_cache_calls.append(k))
        monkeypatch.setattr(
            main,
            "agent_app",
            types.SimpleNamespace(
                invoke=lambda payload: {
                    "response": "Total payment was 100 [1].",
                    "logs": ["ok"],
                    "retrieval_status": "success",
                    "reranker_kind": "minilm",
                    "retrieved_chunks": [(_DummyPoint("c1", "Total payment was 100."), -5.2)],
                }
            ),
        )

        def _make_request(path: str = "/ask", user_role: str = "reviewer", user_id: int = 7) -> Request:
            scope = {
                "type": "http",
                "method": "POST",
                "path": path,
                "headers": [],
                "client": ("127.0.0.1", 12345),
            }
            req = Request(scope)
            req.state.user = {"user_id": user_id, "username": "rev1", "role": user_role}
            return req

        req = _make_request("/ask")
        res1 = main.ask_question(main.QueryRequest(question="What was total payment?"), req)
        assert res1.confidence["level"] == "unscored"
        assert res1.response_id

        # Confirm WITHOUT a >=10-char note -> HTTP 400 (human note required)
        with pytest.raises(HTTPException) as exc_info:
            main.confirm_cache(main.CacheConfirmRequest(response_id=res1.response_id, note="short"), req)
        assert exc_info.value.status_code == 400
        assert "10 characters" in exc_info.value.detail

        # Re-ask and confirm WITH a valid human note -> saves despite top_score=-5.2 (< -4.0 BGE floor)
        res2 = main.ask_question(main.QueryRequest(question="What was total payment?"), req)
        confirm_res = main.confirm_cache(
            main.CacheConfirmRequest(
                response_id=res2.response_id,
                note="Verified manually against audited schedule.",
            ),
            req,
        )
        assert confirm_res["saved"] is True
        assert len(saved_cache_calls) == 1
        assert saved_cache_calls[0]["top_score"] is None

        # Verify no_evidence behaviour on /ask + /cache/confirm stays intact under MiniLM
        monkeypatch.setattr(
            main,
            "agent_app",
            types.SimpleNamespace(
                invoke=lambda payload: {
                    "response": "I don't have relevant information to answer this.",
                    "logs": ["no_candidates"],
                    "retrieval_status": "no_candidates",
                    "reranker_kind": "minilm",
                    "retrieved_chunks": [],
                }
            ),
        )
        res_empty = main.ask_question(main.QueryRequest(question="What is unanswerable?"), req)
        assert res_empty.confidence["level"] == "no_evidence"
        with pytest.raises(HTTPException) as empty_exc:
            main.confirm_cache(
                main.CacheConfirmRequest(
                    response_id=res_empty.response_id,
                    note="Attempted confirm with long enough note.",
                ),
                req,
            )
        assert empty_exc.value.status_code == 400

        # Test /ask and /api/chat/stream when 'reranker_kind' is ABSENT from agent state
        rerank_mod._reranker_instance = types.SimpleNamespace(model_kind="minilm")
        rerank_mod._loaded_reranker_kind = "minilm"

        # 1) Grounded & cited -> 'unscored' via loaded MiniLM fallback
        monkeypatch.setattr(
            main,
            "agent_app",
            types.SimpleNamespace(
                invoke=lambda payload: {
                    "response": "Total payment was 100 [1].",
                    "logs": ["ok"],
                    "retrieval_status": "success",
                    "retrieved_chunks": [(_DummyPoint("c1", "Total payment was 100."), -5.2)],
                }
            ),
        )
        res_ask_absent = main.ask_question(main.QueryRequest(question="What was total payment?"), _make_request("/ask"))
        assert res_ask_absent.confidence["level"] == "unscored"
        pending_ask = get_pending(res_ask_absent.response_id)
        assert pending_ask is not None and pending_ask["top_score"] is None

        async def _collect_stream_result(q_text: str):
            resp = await main.chat_stream(main.QueryRequest(question=q_text), _make_request("/api/chat/stream"))
            events = []
            async for chunk in resp.body_iterator:
                text_chunk = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
                for line in text_chunk.splitlines():
                    if line.startswith("data: "):
                        events.append(json.loads(line[6:]))
            return [ev for ev in events if ev.get("type") == "result"][-1]

        res_stream_absent = asyncio.run(_collect_stream_result("What was total payment?"))
        assert res_stream_absent["confidence"]["level"] == "unscored"
        pending_stream = get_pending(res_stream_absent["response_id"])
        assert pending_stream is not None and pending_stream["top_score"] is None

        # 2) Ungrounded number in /api/chat/stream with reranker_kind absent -> 'low'
        monkeypatch.setattr(
            main,
            "agent_app",
            types.SimpleNamespace(
                invoke=lambda payload: {
                    "response": "Total payment was 9999 [1].",
                    "logs": ["ok"],
                    "retrieval_status": "success",
                    "retrieved_chunks": [(_DummyPoint("c1", "Total payment was 100."), 8.5)],
                }
            ),
        )
        res_stream_ungr = asyncio.run(_collect_stream_result("What was total payment?"))
        assert res_stream_ungr["confidence"]["level"] == "low"
        assert "9999" in res_stream_ungr["confidence"]["signals"]["numbers_ungrounded"]

        # 3) BGE loaded with reranker_kind absent -> BGE calibrated scoring works in stream
        rerank_mod._reranker_instance = types.SimpleNamespace(model_kind="bge")
        rerank_mod._loaded_reranker_kind = "bge"
        monkeypatch.setattr(
            main,
            "agent_app",
            types.SimpleNamespace(
                invoke=lambda payload: {
                    "response": "Total payment was 100 [1].",
                    "logs": ["ok"],
                    "retrieval_status": "success",
                    "retrieved_chunks": [
                        (_DummyPoint("c1", "Total payment was 100."), 5.2),
                        (_DummyPoint("c2", "Payment note 2."), 2.1),
                    ],
                }
            ),
        )
        res_stream_bge = asyncio.run(_collect_stream_result("What was total payment?"))
        assert res_stream_bge["confidence"]["level"] == "high"
    finally:
        db_mod.set_db_path(orig_db_path)


# ── 6. Proof that BGE output is unchanged ────────────────────────────────────

def test_bge_rerank_and_confidence_outputs_unchanged(monkeypatch: pytest.MonkeyPatch):
    _require_bge_local()
    query = "What did the auditor report on CARO 2020 inventory verification?"
    cands = [
        (_DummyPoint("b1", "General corporate governance policy overview."), 0.9),
        (_DummyPoint("b2", "Under CARO 2020 clause (ii), inventory was physically verified at reasonable intervals."), 0.4),
        (_DummyPoint("b3", "Cash flows from financing activities note 12."), 0.3),
    ]

    monkeypatch.delenv("RERANKER_MODEL", raising=False)
    res_default = rerank_mod.rerank_candidates(query, cands, top_n=5)

    rerank_mod._reranker_instance = None
    rerank_mod._loaded_reranker_kind = "bge"
    monkeypatch.setenv("RERANKER_MODEL", "bge")
    res_bge = rerank_mod.rerank_candidates(query, cands, top_n=5)

    assert res_default.reranker_kind == "bge"
    assert res_bge.reranker_kind == "bge"
    assert [p.id for p, _ in res_default] == [p.id for p, _ in res_bge]
    assert [sc for _, sc in res_default] == [sc for _, sc in res_bge]
    assert res_bge[0][0].id == "b2"

    # Confidence scores computed identically with BGE
    c1 = conf_mod.compute_confidence(
        answer="Inventory was physically verified under CARO 2020 [1].",
        question=query,
        citations_map={"1": {"text": cands[1][0].payload["text"]}},
        scores=[sc for _, sc in res_default],
        retrieval_status="success",
        cached=False,
    )
    c2 = conf_mod.compute_confidence(
        answer="Inventory was physically verified under CARO 2020 [1].",
        question=query,
        citations_map={"1": {"text": cands[1][0].payload["text"]}},
        scores=[sc for _, sc in res_bge],
        retrieval_status="success",
        cached=False,
        reranker_kind=res_bge.reranker_kind,
    )
    assert c1 == c2
