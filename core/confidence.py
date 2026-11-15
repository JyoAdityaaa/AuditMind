"""
core/confidence.py — Confidence scoring and badging for AuditMind answers.

Computes a deterministic confidence badge and diagnostic signals for an answer
based on cross-encoder reranker scores, citation coverage, and numeric grounding.
Standard library only. Never raises.
"""

import decimal
import logging
import math
import os
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _get_settings() -> Dict[str, Any]:
    """Read calibration settings from environment at call time, falling back to defaults."""

    def _float_env(name: str, default: float) -> float:
        val = os.getenv(name)
        if val is None:
            return default
        try:
            f = float(val)
            if math.isnan(f) or math.isinf(f):
                return default
            return f
        except (ValueError, TypeError):
            return default

    def _int_env(name: str, default: int) -> int:
        val = os.getenv(name)
        if val is None:
            return default
        try:
            return int(val)
        except (ValueError, TypeError):
            return default

    return {
        "CONF_LOW_LOGIT": _float_env("CONF_LOW_LOGIT", -4.0),
        "CONF_HIGH_LOGIT": _float_env("CONF_HIGH_LOGIT", 3.0),
        "CONF_SUPPORT_LOGIT": _float_env("CONF_SUPPORT_LOGIT", 0.0),
        "CONF_MARGIN_FULL": _float_env("CONF_MARGIN_FULL", 2.0),
        "CONF_HIGH_SCORE": _int_env("CONF_HIGH_SCORE", 70),
        "CONF_MEDIUM_SCORE": _int_env("CONF_MEDIUM_SCORE", 40),
    }


def _strip_generated_at(text: str) -> str:
    """Remove trailing '*Generated at: ...*' line and normalize whitespace."""
    if not text:
        return ""
    # Strip multiline or inline Generated at patterns
    cleaned = re.sub(
        r"(\n|\r|\A)\s*\*?Generated at:.*?(?=\n|\r|\Z)",
        "",
        text,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\*?Generated at:.*?(?:\*|$)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip()


def _extract_decimals(text: str) -> set:
    """Extract numeric values using (?<![\\w.])\\d[\\d,]*(?:\\.\\d+)? and return as Decimals."""
    results = set()
    if not text:
        return results
    for m in re.finditer(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", text):
        raw = m.group(0).replace(",", "")
        try:
            results.add(decimal.Decimal(raw))
        except decimal.InvalidOperation:
            pass
    return results


def _compute_confidence_impl(
    answer: str,
    question: str,
    citations_map: Optional[Any],
    scores: Optional[Any],
    retrieval_status: Optional[str],
    cached: bool,
) -> Dict[str, Any]:
    # 1. Cached answers
    if cached is True:
        return {
            "level": "verified",
            "score": None,
            "reasons": [
                {
                    "text": "Previously confirmed and saved to the shared cache",
                    "tone": "ok",
                }
            ],
            "signals": {
                "top_score": None,
                "margin": None,
                "supporting_chunks": 0,
                "citation_coverage": None,
                "numbers_total": 0,
                "numbers_ungrounded": [],
                "cited_sources": 0,
                "raw_score": None,
            },
            "version": "conf-1",
        }

    # Normalize answer and question types
    if answer is None:
        raw_answer = ""
    elif not isinstance(answer, str):
        raw_answer = str(answer)
    else:
        raw_answer = answer

    if question is None:
        clean_question = ""
    elif not isinstance(question, str):
        clean_question = str(question)
    else:
        clean_question = question

    # 2. Strip Generated at and check for refusal / no candidates
    clean_answer = _strip_generated_at(raw_answer)
    lower_answer = clean_answer.lower()
    is_refusal = (
        retrieval_status == "no_candidates"
        or "don't have relevant information" in lower_answer
        or "do not have relevant information" in lower_answer
        or "only answers questions about the uploaded" in lower_answer
    )

    if is_refusal:
        return {
            "level": "no_evidence",
            "score": None,
            "reasons": [
                {
                    "text": "The documents contain no matching information",
                    "tone": "bad",
                }
            ],
            "signals": {
                "top_score": None,
                "margin": None,
                "supporting_chunks": 0,
                "citation_coverage": None,
                "numbers_total": 0,
                "numbers_ungrounded": [],
                "cited_sources": 0,
                "raw_score": None,
            },
            "version": "conf-1",
        }

    # Validate scores list
    valid_scores: List[float] = []
    if isinstance(scores, (list, tuple)):
        for s in scores:
            if s is not None:
                try:
                    f = float(s)
                    if not math.isnan(f) and not math.isinf(f):
                        valid_scores.append(f)
                except (ValueError, TypeError):
                    pass

    # Sort descending so best score is the maximum, margin is non-negative,
    # and supporting passages are counted on the top 5 scores.
    valid_scores.sort(reverse=True)

    # 3. Unscored if scores is None or empty
    if scores is None or len(valid_scores) == 0:
        return {
            "level": "unscored",
            "score": None,
            "reasons": [
                {
                    "text": "Retrieval scores were not available for this answer",
                    "tone": "warn",
                }
            ],
            "signals": {
                "top_score": None,
                "margin": None,
                "supporting_chunks": 0,
                "citation_coverage": None,
                "numbers_total": 0,
                "numbers_ungrounded": [],
                "cited_sources": 0,
                "raw_score": None,
            },
            "version": "conf-1",
        }

    # 4. Read settings at call time
    settings = _get_settings()
    conf_low = settings["CONF_LOW_LOGIT"]
    conf_high = settings["CONF_HIGH_LOGIT"]
    conf_support = settings["CONF_SUPPORT_LOGIT"]
    conf_margin_full = settings["CONF_MARGIN_FULL"]
    conf_high_score = settings["CONF_HIGH_SCORE"]
    conf_medium_score = settings["CONF_MEDIUM_SCORE"]

    # --- Signal: s_top ---
    best_score = valid_scores[0]
    top_score_signal = round(best_score, 4)
    if conf_high <= conf_low:
        s_top = 1.0 if best_score >= conf_high else 0.0
    else:
        s_top = (best_score - conf_low) / (conf_high - conf_low)
    s_top = max(0.0, min(1.0, float(s_top)))

    # --- Signal: s_margin ---
    if len(valid_scores) == 1:
        s_margin = 0.5
        margin_signal = 0.5
    else:
        second_best = valid_scores[1]
        margin_val = max(0.0, best_score - second_best)
        margin_signal = round(margin_val, 4)
        if conf_margin_full <= 0:
            s_margin = 1.0 if margin_val >= 0 else 0.0
        else:
            s_margin = margin_val / conf_margin_full
        s_margin = max(0.0, min(1.0, float(s_margin)))

    # --- Signal: s_support ---
    supporting_chunks = sum(1 for s in valid_scores[:5] if s >= conf_support)
    if supporting_chunks == 0:
        s_support = 0.0
    elif supporting_chunks == 1:
        s_support = 0.5
    else:
        s_support = 1.0

    # --- Signal: s_cov & cited_sources ---
    citation_matches = re.findall(r"\[(\d+)\]", clean_answer)
    cited_marker_nums = sorted(list(set(citation_matches)), key=lambda x: int(x))
    cited_sources = len(cited_marker_nums)

    # Split into statements by newline and sentence ends
    raw_statements = []
    for line in clean_answer.split("\n"):
        line = line.strip()
        if not line:
            continue
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\[])", line)
        for p in parts:
            p_clean = p.strip()
            if p_clean:
                raw_statements.append(p_clean)

    valid_statements = [s for s in raw_statements if len(s) >= 15]
    if not valid_statements:
        if cited_sources > 0:
            s_cov = 1.0
            cov_signal = 1.0
        else:
            s_cov = 0.0
            cov_signal = 0.0
    else:
        cited_stmts = [s for s in valid_statements if re.search(r"\[\d+\]", s)]
        s_cov = len(cited_stmts) / len(valid_statements)
        cov_signal = round(s_cov, 4)

    # --- Signal: s_num (numeric grounding) ---
    # Extract numbers from question to ignore
    question_decimals = _extract_decimals(clean_question)

    # Collect cited chunk texts from citations_map
    cited_chunk_texts: List[str] = []
    if isinstance(citations_map, dict):
        if cited_sources > 0:
            for num_str in cited_marker_nums:
                entry = citations_map.get(num_str)
                if entry is None:
                    try:
                        entry = citations_map.get(int(num_str))
                    except (ValueError, TypeError):
                        pass
                if isinstance(entry, dict):
                    t = entry.get("text", "")
                    if t:
                        cited_chunk_texts.append(str(t))
                elif isinstance(entry, str):
                    cited_chunk_texts.append(entry)
        else:
            for entry in citations_map.values():
                if isinstance(entry, dict):
                    t = entry.get("text", "")
                    if t:
                        cited_chunk_texts.append(str(t))
                elif isinstance(entry, str):
                    cited_chunk_texts.append(entry)
    elif isinstance(citations_map, (list, tuple)):
        for item in citations_map:
            if isinstance(item, dict):
                t = item.get("text", "")
                if t:
                    cited_chunk_texts.append(str(t))
            elif isinstance(item, str):
                cited_chunk_texts.append(item)

    # Extract all decimal values from cited chunk texts
    chunk_decimals = set()
    for c_text in cited_chunk_texts:
        chunk_decimals.update(_extract_decimals(c_text))

    # Extract numbers from answer (after stripping citation markers)
    answer_no_cits = re.sub(r"\[\d+\]", "", clean_answer)
    candidate_numbers = []

    for m in re.finditer(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", answer_no_cits):
        raw_str = m.group(0)
        cleaned_str = raw_str.replace(",", "")
        try:
            d = decimal.Decimal(cleaned_str)
        except decimal.InvalidOperation:
            continue

        # Ignore integers from 0 to 9 without decimals
        if "." not in raw_str and 0 <= d <= 9 and d == int(d):
            continue

        # Ignore any number that also appears in the question
        if d in question_decimals:
            continue

        candidate_numbers.append((raw_str, d))

    numbers_total = len(candidate_numbers)
    ungrounded_list: List[str] = []
    grounded_count = 0

    for raw_str, d in candidate_numbers:
        if d in chunk_decimals:
            grounded_count += 1
        else:
            if raw_str not in ungrounded_list:
                ungrounded_list.append(raw_str)

    if numbers_total == 0:
        s_num = 1.0
    else:
        s_num = grounded_count / numbers_total

    numbers_ungrounded = ungrounded_list[:5]

    # 5. Hard rules (force level "low")
    hard_rules_fired = False
    bad_reasons: List[Dict[str, str]] = []

    if cited_sources == 0:
        hard_rules_fired = True
        bad_reasons.append({"text": "The answer has no citations", "tone": "bad"})

    if len(ungrounded_list) > 0:
        hard_rules_fired = True
        for ungrounded_num in ungrounded_list[:3]:
            bad_reasons.append(
                {
                    "text": f"Number {ungrounded_num} was not found in the cited text",
                    "tone": "bad",
                }
            )

    if best_score < conf_low:
        hard_rules_fired = True
        bad_reasons.append(
            {
                "text": "The best matching passage is a weak match",
                "tone": "bad",
            }
        )

    # 6. Composite calculation & level determination
    composite = round(
        100
        * (
            0.40 * s_top
            + 0.15 * s_margin
            + 0.15 * s_support
            + 0.15 * s_cov
            + 0.15 * s_num
        )
    )
    composite = max(0, min(100, int(composite)))
    raw_score = composite

    if hard_rules_fired:
        level = "low"
        max_allowed = max(0, conf_medium_score - 1)
        final_score = min(composite, max_allowed)
    elif (composite >= conf_high_score and supporting_chunks >= 2) or (
        composite >= conf_high_score and s_margin >= 1.0
    ):
        level = "high"
        final_score = composite
    elif composite >= conf_medium_score:
        level = "medium"
        final_score = composite
    else:
        level = "low"
        final_score = composite

    # 7. Diagnostic Reasons
    reasons: List[Dict[str, str]] = list(bad_reasons)

    # Numeric grounding reason
    if numbers_total > 0 and len(ungrounded_list) == 0:
        if numbers_total == 1:
            reasons.append(
                {
                    "text": "The number in the answer was found in the cited text",
                    "tone": "ok",
                }
            )
        else:
            reasons.append(
                {
                    "text": f"All {numbers_total} numbers in the answer were found in the cited text",
                    "tone": "ok",
                }
            )
    elif numbers_total == 0 and len(ungrounded_list) == 0:
        reasons.append(
            {
                "text": "No numbers to verify in the answer",
                "tone": "ok",
            }
        )

    # Top passage relevance reason
    if best_score >= conf_low:
        if s_top >= 0.7:
            reasons.append(
                {"text": "Strong passage relevance match", "tone": "ok"}
            )
        elif s_top >= 0.3:
            reasons.append(
                {"text": "Moderate passage relevance match", "tone": "ok"}
            )
        else:
            reasons.append(
                {"text": "Borderline passage relevance match", "tone": "warn"}
            )

    # Supporting chunks reason
    if supporting_chunks >= 2:
        reasons.append(
            {
                "text": f"{supporting_chunks} supporting passages above the relevance threshold",
                "tone": "ok",
            }
        )
    elif supporting_chunks == 1:
        reasons.append(
            {
                "text": "1 supporting passage above the relevance threshold",
                "tone": "warn",
            }
        )
    else:
        reasons.append(
            {
                "text": "No supporting passages above the relevance threshold",
                "tone": "warn",
            }
        )

    # Citation coverage reason
    if cited_sources > 0:
        pct = int(round(cov_signal * 100))
        if cov_signal >= 1.0:
            reasons.append(
                {"text": "All statements carry citations", "tone": "ok"}
            )
        elif cov_signal >= 0.7:
            reasons.append(
                {"text": f"{pct} percent of statements carry a citation", "tone": "ok"}
            )
        else:
            reasons.append(
                {
                    "text": f"Only {pct} percent of statements carry a citation",
                    "tone": "warn",
                }
            )

    # Relevance margin reason (optional helper when alternative passages exist)
    if len(valid_scores) > 1 and s_margin < 0.25:
        reasons.append(
            {
                "text": "Narrow relevance margin over alternative passages",
                "tone": "warn",
            }
        )

    return {
        "level": level,
        "score": final_score,
        "reasons": reasons,
        "signals": {
            "top_score": top_score_signal,
            "margin": margin_signal,
            "supporting_chunks": supporting_chunks,
            "citation_coverage": cov_signal,
            "numbers_total": numbers_total,
            "numbers_ungrounded": numbers_ungrounded,
            "cited_sources": cited_sources,
            "raw_score": raw_score,
        },
        "version": "conf-1",
    }


def compute_confidence(
    answer: str = "",
    question: str = "",
    citations_map: Optional[Any] = None,
    scores: Optional[Any] = None,
    retrieval_status: Optional[str] = None,
    cached: bool = False,
) -> Dict[str, Any]:
    """
    Compute confidence badge and diagnostic signals for an AuditMind answer.
    Never raises an exception.
    """
    try:
        return _compute_confidence_impl(
            answer=answer,
            question=question,
            citations_map=citations_map,
            scores=scores,
            retrieval_status=retrieval_status,
            cached=cached,
        )
    except Exception as e:
        logger.warning("compute_confidence internal error: %s", type(e).__name__)
        return {
            "level": "unscored",
            "score": None,
            "reasons": [{"text": "Confidence could not be computed", "tone": "warn"}],
            "signals": {
                "top_score": None,
                "margin": None,
                "supporting_chunks": 0,
                "citation_coverage": None,
                "numbers_total": 0,
                "numbers_ungrounded": [],
                "cited_sources": 0,
                "raw_score": None,
            },
            "version": "conf-1",
        }
