import os
import time
import logging
import threading
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder
from core.search import hybrid_search

RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", "5"))
RERANK_TOP_N_WIDE = int(os.getenv("RERANK_TOP_N_WIDE", "10"))
RERANK_MARGIN = 8.0
RERANK_FLOOR = -15.0

logger = logging.getLogger("AuditMind")

# 1. Load environment variables
load_dotenv()

_reranker_instance = None
_loaded_reranker_kind = "bge"
_reranker_lock = threading.Lock()

MINILM_DIR_NAME = "ms-marco-MiniLM-L-6-v2-onnx-int8"
MINILM_SUBFOLDER = "onnx"
MINILM_ONNX_FILE = "model_quint8_avx2.onnx"

class RerankResult(list):
    """
    List of (point, score) tuples returned by rerank_candidates.
    Includes metadata flag rerank_fallback=True if scoring failed and
    fallback to fused (RRF) order occurred, and reranker_kind ('bge' or 'minilm').
    """
    def __init__(self, items=(), rerank_fallback: bool = False, reranker_kind: str = "bge"):
        super().__init__(items)
        self.rerank_fallback = rerank_fallback
        self.reranker_kind = reranker_kind


class ONNXCrossEncoder:
    """
    ONNX Runtime Int8 Quantized Cross-Encoder wrapper.
    Exposes an identical .predict(pairs) interface matching SentenceTransformers CrossEncoder.
    """
    def __init__(
        self,
        model_dir: str,
        file_name: str = "model_quantized.onnx",
        subfolder: str = "",
        model_kind: str = "bge",
        local_files_only: bool = False,
    ):
        import onnxruntime
        from optimum.onnxruntime import ORTModelForSequenceClassification
        from transformers import AutoTokenizer
        if model_kind == "minilm":
            print(f"Loading ONNX Int8 Quantized MiniLM reranker from '{model_dir}' (intra_op_num_threads=4, inter_op_num_threads=2)...")
        else:
            print(f"Loading ONNX Int8 Quantized reranker from '{model_dir}' (intra_op_num_threads=4, inter_op_num_threads=2)...")
        
        session_options = onnxruntime.SessionOptions()
        session_options.intra_op_num_threads = 4
        session_options.inter_op_num_threads = 2
        session_options.enable_cpu_mem_arena = True
        session_options.enable_mem_pattern = True
        
        self.model_kind = model_kind
        tok_kwargs = {"local_files_only": True} if local_files_only else {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, **tok_kwargs)
        ort_kwargs = {
            "file_name": file_name,
            "session_options": session_options,
        }
        if subfolder:
            ort_kwargs["subfolder"] = subfolder
        if local_files_only:
            ort_kwargs["local_files_only"] = True
        self.model = ORTModelForSequenceClassification.from_pretrained(
            model_dir,
            **ort_kwargs,
        )

    def predict(self, pairs):
        if not pairs:
            return []
        inputs = self.tokenizer(
            pairs, 
            padding=True, 
            truncation=True, 
            max_length=512, 
            return_tensors="pt"
        )
        outputs = self.model(**inputs)
        logits = outputs.logits.squeeze(-1).detach().cpu().numpy()
        return logits

def get_active_reranker_kind(model=None) -> str:
    """
    Return the active reranker kind ('minilm' or 'bge') based on the loaded model
    instance, never trusting env configuration alone.
    """
    target = _reranker_instance if model is None else model
    if target is None:
        return _loaded_reranker_kind
    kind = getattr(target, "model_kind", None)
    if kind in ("minilm", "bge"):
        return kind
    name = str(getattr(target, "model_name", "") or "").lower()
    if "minilm" in name:
        return "minilm"
    return "bge"


def _load_bge_reranker(base_dir: str):
    """Load the default BGE ONNX Int8 reranker, falling back to PyTorch CrossEncoder."""
    onnx_dir = os.path.join(base_dir, "models", "bge-reranker-base-onnx-int8")
    if os.path.exists(onnx_dir) and os.path.exists(os.path.join(onnx_dir, "model_quantized.onnx")):
        try:
            inst = ONNXCrossEncoder(onnx_dir)
            print("ONNX Int8 Quantized CrossEncoder loaded successfully.")
            return inst
        except Exception as e:
            print(f"Could not load ONNX model ({e}), falling back to PyTorch CrossEncoder...")
            return CrossEncoder("BAAI/bge-reranker-base", max_length=512, device="cpu")
    print("Loading local PyTorch reranker model (BAAI/bge-reranker-base)...")
    return CrossEncoder("BAAI/bge-reranker-base", max_length=512, device="cpu")


def get_reranker_model():
    """
    Thread-safe lazy loader for the reranker model.
    Selects MiniLM or BGE from RERANKER_MODEL ('bge' default, or 'minilm').
    Falls back to BGE with a clear warning if MiniLM files are missing or fail to load.
    """
    global _reranker_instance, _loaded_reranker_kind
    if _reranker_instance is None:
        with _reranker_lock:
            if _reranker_instance is None:
                t0 = time.time()
                base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                raw_setting = (os.getenv("RERANKER_MODEL") or "bge").strip().lower()
                if raw_setting not in ("bge", "minilm"):
                    msg = f"Unknown RERANKER_MODEL='{raw_setting}'; falling back to BGE reranker."
                    logger.warning(msg)
                    print(msg)
                    requested = "bge"
                else:
                    requested = raw_setting

                loaded = None
                loaded_kind = "bge"
                if requested == "minilm":
                    minilm_dir = os.path.join(base_dir, "models", MINILM_DIR_NAME)
                    minilm_onnx = os.path.join(minilm_dir, MINILM_SUBFOLDER, MINILM_ONNX_FILE)
                    minilm_cfg = os.path.join(minilm_dir, "config.json")
                    if os.path.exists(minilm_onnx) and os.path.exists(minilm_cfg):
                        try:
                            loaded = ONNXCrossEncoder(
                                minilm_dir,
                                file_name=MINILM_ONNX_FILE,
                                subfolder=MINILM_SUBFOLDER,
                                model_kind="minilm",
                                local_files_only=True,
                            )
                            loaded_kind = "minilm"
                            print("ONNX Int8 Quantized MiniLM CrossEncoder loaded successfully.")
                        except Exception as e:
                            msg = (
                                f"Could not load MiniLM ONNX reranker from '{minilm_onnx}' ({e}); "
                                "falling back to BGE reranker."
                            )
                            logger.warning(msg)
                            print(msg)
                    else:
                        msg = (
                            f"MiniLM reranker requested (RERANKER_MODEL=minilm) but local model files "
                            f"were not found at '{minilm_onnx}'. Falling back to BGE reranker."
                        )
                        logger.warning(msg)
                        print(msg)

                if loaded is None:
                    loaded = _load_bge_reranker(base_dir)
                    loaded_kind = "bge"

                _reranker_instance = loaded
                _loaded_reranker_kind = loaded_kind
                t_load = time.time() - t0
                logger.info("Reranker model loaded in %.2fs (model=%s)", t_load, loaded_kind)
    return _reranker_instance

def __getattr__(name):
    if name == "reranker":
        return get_reranker_model()
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

def _score_pairs_in_batches(model, flat_pairs, batch_size):
    """
    Scores flat_pairs with the model in mini-batches.
    Returns a list of float scores matching single-batch output.
    """
    import numpy as np
    scores = []
    for i in range(0, len(flat_pairs), batch_size):
        batch = flat_pairs[i : i + batch_size]
        batch_scores = model.predict(batch)
        if hasattr(batch_scores, "tolist"):
            scores.extend(batch_scores.tolist())
        elif isinstance(batch_scores, (list, tuple)):
            scores.extend(batch_scores)
        else:
            scores.extend(np.atleast_1d(batch_scores).tolist())
    return scores


def rerank_candidates(query, candidates, top_n=None):
    """
    Takes a query and a list of Qdrant point objects,
    pairs them, scores them with the Cross-Encoder, and returns the sorted top_n.
    """
    if top_n is None:
        top_n = RERANK_TOP_N

    if not candidates:
        return RerankResult([], rerank_fallback=False, reranker_kind=get_active_reranker_kind())

    # 1. Prepare input pairs. Split long chunks using a sliding window.
    flat_pairs = []
    pair_to_point_idx = []
    
    for idx, (point, _) in enumerate(candidates):
        # Use embed_text for scoring if available — it contains the context prefix
        # that was used during vector indexing, keeping reranker and retrieval aligned.
        chunk_text = point.payload.get("embed_text") or point.payload["text"]
        char_len = len(chunk_text)
        if char_len > 1800:
            # Overlapping windows of 1800 chars, ~200 char overlap
            stride = 1600
            for start in range(0, char_len, stride):
                segment = chunk_text[start:start+1800]
                flat_pairs.append([query, segment])
                pair_to_point_idx.append(idx)
                if start + 1800 >= char_len:
                    break
        else:
            flat_pairs.append([query, chunk_text])
            pair_to_point_idx.append(idx)
    
    # 2. Predict relevance scores (higher means more relevant)
    logger.info(f"Reranking {len(candidates)} candidates (expanded to {len(flat_pairs)} segments)...")
    if os.getenv("DEBUG_RERANK"):
        for i, (query_text, chunk_text) in enumerate(flat_pairs):
            char_len = len(chunk_text)
            est_tokens = char_len // 4
            flag = "  *** TRUNCATION RISK (>500 est. tokens) ***" if est_tokens > 500 else ""
            print(f"  [TOKEN DIAG] Segment {i+1} for Candidate {pair_to_point_idx[i]+1}: {char_len} chars, ~{est_tokens} tokens{flag}")
            
    model = get_reranker_model()
    active_kind = get_active_reranker_kind(model)
    try:
        batch_size = int(os.getenv("RERANK_BATCH_SIZE", "8"))
    except (ValueError, TypeError):
        batch_size = 8

    t_rerank_start = time.time()
    scores = None
    try:
        with _reranker_lock:
            scores = _score_pairs_in_batches(model, flat_pairs, batch_size=batch_size)
    except Exception as exc:
        logger.warning(
            "Reranker scoring failed with %s: %s. Retrying once with batch size 2...",
            type(exc).__name__,
            exc,
        )
        try:
            with _reranker_lock:
                scores = _score_pairs_in_batches(model, flat_pairs, batch_size=2)
        except Exception as retry_exc:
            logger.warning(
                "Reranker retry failed with %s: %s. Returning candidates in fused (RRF) order.",
                type(retry_exc).__name__,
                retry_exc,
            )
            return RerankResult(candidates[:top_n], rerank_fallback=True, reranker_kind=active_kind)

    t_rerank = time.time() - t_rerank_start
    print(f"  [STAGE 4] Cross-Encoder Reranking ({len(candidates)} candidates, {len(flat_pairs)} segments, batch_size={batch_size}): {t_rerank:.3f} s")
    
    # 3. Aggregate max score per point (MaxP)
    max_scores = {}
    for pair_idx, score in enumerate(scores):
        pt_idx = pair_to_point_idx[pair_idx]
        if pt_idx not in max_scores or score > max_scores[pt_idx]:
            max_scores[pt_idx] = score

    # 4. Filter and Sort
    # Combine point with its new max cross-encoder score
    scored_results = []
    for pt_idx, score in max_scores.items():
        point_obj = candidates[pt_idx][0]
        scored_results.append((point_obj, float(score)))
        
    if not scored_results:
        return RerankResult([], rerank_fallback=False, reranker_kind=active_kind)
        
    scored_results.sort(key=lambda x: (x[1], str(x[0].id)), reverse=True)

    # MiniLM is not calibrated to BGE's margin/floor cutoffs: keep the top_n ranked items directly.
    if active_kind == "minilm":
        return RerankResult(scored_results[:top_n], rerank_fallback=False, reranker_kind="minilm")

    best_score = scored_results[0][1]
    
    reranked_results = []
    for item in scored_results:
        point_obj, score = item
        # Always keep at least the very first one if candidates exist, or if it passes floors
        if len(reranked_results) == 0 or (score >= (best_score - RERANK_MARGIN) and score >= RERANK_FLOOR):
            reranked_results.append(item)
            
    return RerankResult(reranked_results[:top_n], rerank_fallback=False, reranker_kind="bge")

if __name__ == "__main__":
    test_query = "What is the penalty risk under Section 194C?"
    print(f"\nQuery: '{test_query}'\n")
    
    # Get top 15 candidate points using hybrid search
    print("Fetching candidates from Hybrid Search...")
    candidates = hybrid_search(test_query, limit=15)
    
    print("\n--- CANDIDATES BEFORE RERANKING ---")
    for idx, (hit, score) in enumerate(candidates):
        print(f"Rank {idx+1} (RRF Score: {score:.5f}): {hit.payload['text'][:140]}...")
        
    # Run the reranker
    print("\n--- RUNNING CROSS-ENCODER RERANKER ---")
    top_results = rerank_candidates(test_query, candidates, top_n=2)
    
    print("\n--- FINAL RESULTS AFTER RERANKING ---")
    for idx, (hit, score) in enumerate(top_results):
        # bge-reranker-base scores are raw logits, but higher values always indicate stronger relevance
        print(f"Rank {idx+1} (Reranker Score: {score:.4f}): {hit.payload['text'][:160]}...")
