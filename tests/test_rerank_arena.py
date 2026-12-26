"""
tests/test_rerank_arena.py — Regression tests for ONNXCrossEncoder memory arena & pattern settings.

Verifies that:
1. ONNXCrossEncoder configures SessionOptions with enable_cpu_mem_arena=True,
   enable_mem_pattern=True, intra_op_num_threads=4, inter_op_num_threads=2,
   and logs the accurate intra_op_num_threads=4 message (fails on main before fix).
2. Real offline ONNXCrossEncoder scoring through rerank_candidates() produces
   deterministic scores and ranking without network access.
"""

import inspect
import os
import socket
import sys
import types
from pathlib import Path
from typing import Dict, Optional

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Prevent import-time network side effects in core.search if imported fresh
_IMPORT_ENV_DEFAULTS = {
    "TESTING": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "QDRANT_URL": "",
    "QDRANT_API_KEY": "",
}
_PRE_IMPORT_ENV: Dict[str, Optional[str]] = {}
_DEFERRED = "core.search" not in sys.modules
if _DEFERRED:
    for _k, _v in _IMPORT_ENV_DEFAULTS.items():
        _PRE_IMPORT_ENV[_k] = os.environ.get(_k)
        os.environ[_k] = _v

import core.rerank as rerank_mod

if _DEFERRED:
    for _k, _orig in _PRE_IMPORT_ENV.items():
        if _orig is None:
            os.environ.pop(_k, None)
        else:
            os.environ[_k] = _orig


@pytest.fixture
def offline_onnx_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("QDRANT_URL", "")
    monkeypatch.setenv("QDRANT_API_KEY", "")

    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex

    def _is_socketpair() -> bool:
        for fi in inspect.stack()[1:6]:
            if fi.function == "socketpair" and fi.filename.endswith("socket.py"):
                return True
        return False

    def _blocked_connect(*args, **kwargs):
        if _is_socketpair():
            return orig_connect(*args, **kwargs)
        raise OSError(f"Network blocked in test: connect{args}")

    def _blocked_connect_ex(*args, **kwargs):
        if _is_socketpair():
            return orig_connect_ex(*args, **kwargs)
        raise OSError(f"Network blocked in test: connect_ex{args}")

    monkeypatch.setattr(socket.socket, "connect", _blocked_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked_connect_ex)
    monkeypatch.setattr(socket, "create_connection", lambda *a, **kw: (_ for _ in ()).throw(OSError("Network blocked")))
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: (_ for _ in ()).throw(OSError("Network blocked")))

    onnx_dir = Path(ROOT) / "models" / "bge-reranker-base-onnx-int8"
    if not (onnx_dir / "model_quantized.onnx").exists():
        pytest.skip("ONNX int8 reranker model not present locally")
    return str(onnx_dir)


def test_onnx_reranker_session_options_enable_arena_and_mem_pattern(offline_onnx_env, capsys):
    """ONNXCrossEncoder must enable cpu_mem_arena + mem_pattern and log intra_op_num_threads=4."""
    model = rerank_mod.ONNXCrossEncoder(offline_onnx_env)
    captured = capsys.readouterr().out

    sess_opts = model.model.model.get_session_options()
    assert sess_opts.enable_cpu_mem_arena is True
    assert sess_opts.enable_mem_pattern is True
    assert sess_opts.intra_op_num_threads == 4
    assert sess_opts.inter_op_num_threads == 2

    assert "intra_op_num_threads=4" in captured
    assert "intra_op_num_threads=2" not in captured


def test_onnx_reranker_scores_and_ranking_deterministic(offline_onnx_env, monkeypatch: pytest.MonkeyPatch):
    """Enabling ORT arena/pattern preserves deterministic rerank_candidates scores and ordering."""
    model = rerank_mod.ONNXCrossEncoder(offline_onnx_env)
    monkeypatch.setattr(rerank_mod, "get_reranker_model", lambda: model)
    monkeypatch.setenv("RERANK_BATCH_SIZE", "8")

    query = "What did the auditor report on CARO 2020 inventory verification and Rule 11 audit trail?"
    raw_texts = [
        "Property plant and equipment deprecation schedule note 4 for machinery.",
        "Under CARO 2020 clause (ii), physical verification of inventory was conducted by management at reasonable intervals.",
        "Related party remuneration paid to managing director during FY 2025-26.",
        "Rule 11(g) of Companies (Audit and Auditors) Rules: the company used accounting software with audit trail (edit log) enabled.",
        "Cash flow statement operating activities working capital adjustments.",
        ("Supplementary notes on segment revenue geographic disaggregation. " * 35),  # > 1800 chars (split path)
        "Statutory dues disputed before appellate authorities under Goods and Services Tax Act.",
        "Borrowings secured against current assets and quarterly statements filed with banks.",
    ]
    candidates = [
        (types.SimpleNamespace(id=f"c-{i}", payload={"text": t, "embed_text": t}), 1.0 / (i + 1))
        for i, t in enumerate(raw_texts)
    ]

    res1 = rerank_mod.rerank_candidates(query, candidates, top_n=5)
    res2 = rerank_mod.rerank_candidates(query, candidates, top_n=5)

    assert res1.rerank_fallback is False
    assert res2.rerank_fallback is False
    assert [p.id for p, _ in res1] == [p.id for p, _ in res2]
    assert [sc for _, sc in res1] == [sc for _, sc in res2]
    assert res1[0][0].id in {"c-1", "c-3"}
