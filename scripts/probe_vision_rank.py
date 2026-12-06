"""
scripts/probe_vision_rank.py — Probe fusion and rerank ranks for page 16 vision chunks (T3 & T4).
"""
import os
import json
from dotenv import load_dotenv

load_dotenv()

from core.search import hybrid_search
from core.rerank import (
    get_reranker_model,
    _score_pairs_in_batches,
    RERANK_TOP_N,
    RERANK_MARGIN,
    RERANK_FLOOR,
)


def get_queries():
    golden_path = os.path.join("eval_snapshot", "golden_set.json")
    t3_query = "What is the total Old Age Pension withdrawn from bank?"
    t4_query = "What was the pension withdrawn in May 2017?"
    if os.path.exists(golden_path):
        with open(golden_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            for item in data:
                if item.get("id") == "T3":
                    t3_query = item.get("question", t3_query)
                elif item.get("id") == "T4":
                    t4_query = item.get("question", t4_query)
    return [("T3", t3_query), ("T4", t4_query)]


def probe_query(qid: str, query: str):
    search_limit = 30
    candidates = hybrid_search(query, limit=search_limit)

    in_candidates = False
    fused_rank = None

    for rank, (cand, score) in enumerate(candidates, start=1):
        p = cand.payload or {}
        cid = str(p.get("chunk_id", ""))
        page = p.get("page")
        if (page == 16 or str(page) == "16") and cid.startswith("vision-"):
            in_candidates = True
            fused_rank = rank
            break

    model = get_reranker_model()
    flat_pairs = []
    pair_to_point_idx = []
    for idx, (point, _) in enumerate(candidates):
        chunk_text = point.payload.get("embed_text") or point.payload.get("text", "")
        char_len = len(chunk_text)
        if char_len > 1800:
            for start in range(0, char_len, 1600):
                flat_pairs.append([query, chunk_text[start:start+1800]])
                pair_to_point_idx.append(idx)
                if start + 1800 >= char_len:
                    break
        else:
            flat_pairs.append([query, chunk_text])
            pair_to_point_idx.append(idx)

    scores = _score_pairs_in_batches(model, flat_pairs, batch_size=8)
    max_scores = {}
    for pair_idx, score in enumerate(scores):
        pt_idx = pair_to_point_idx[pair_idx]
        if pt_idx not in max_scores or score > max_scores[pt_idx]:
            max_scores[pt_idx] = score

    scored_candidates = []
    for pt_idx, score in max_scores.items():
        scored_candidates.append((candidates[pt_idx][0], float(score)))

    scored_candidates.sort(key=lambda x: (x[1], str(x[0].id)), reverse=True)
    best_score = scored_candidates[0][1] if scored_candidates else 0.0

    reranked_cut = []
    for item in scored_candidates:
        pt, score = item
        if len(reranked_cut) == 0 or (score >= (best_score - RERANK_MARGIN) and score >= RERANK_FLOOR):
            reranked_cut.append(item)
    final_cut = reranked_cut[:RERANK_TOP_N]
    final_cut_ids = {pt.id for pt, _ in final_cut}

    rerank_rank = None
    rerank_score = None
    survives = False

    if in_candidates:
        for r_rank, (pt, sc) in enumerate(scored_candidates, start=1):
            p = pt.payload or {}
            cid = str(p.get("chunk_id", ""))
            page = p.get("page")
            if (page == 16 or str(page) == "16") and cid.startswith("vision-"):
                rerank_rank = r_rank
                rerank_score = sc
                survives = pt.id in final_cut_ids
                break

    return {
        "qid": qid,
        "in_candidates": "Yes" if in_candidates else "No",
        "fused_rank": str(fused_rank) if fused_rank is not None else "-",
        "rerank_rank": str(rerank_rank) if rerank_rank is not None else "-",
        "rerank_score": f"{rerank_score:.3f}" if rerank_score is not None else "-",
        "best_score": f"{best_score:.3f}",
        "survives": "Yes" if survives else "No",
    }


def main():
    queries = get_queries()
    rows = [probe_query(qid, q) for qid, q in queries]

    header = f"{'Query':<6} | {'In Candidates':<13} | {'Fused Rank':<10} | {'Rerank Rank':<11} | {'Score':<8} | {'Best Score':<10} | {'Survives Cut':<12}"
    sep = "-" * len(header)
    print(header)
    print(sep)
    for r in rows:
        print(f"{r['qid']:<6} | {r['in_candidates']:<13} | {r['fused_rank']:<10} | {r['rerank_rank']:<11} | {r['score']:<8} | {r['best_score']:<10} | {r['survives']:<12}")


if __name__ == "__main__":
    main()
