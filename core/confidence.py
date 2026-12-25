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
from typing import Any, Dict, List, Optional, Tuple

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
        "CONF_COVERAGE_MIN": _float_env("CONF_COVERAGE_MIN", 0.5),
    }


def _is_heading_line(line: str) -> bool:
    """Return True if line is a Markdown heading (starting with 1 to 6 # characters)."""
    return bool(re.match(r"^#{1,6}(?:\s+|$)", line.strip()))


def _is_list_line(line: str) -> bool:
    """Return True if line starts with -, *, or a number followed by . or )."""
    return bool(re.match(r"^(?:[-*](?![*-])|\d+[.)])(?:\s+|$)", line.strip()))


MONTHS_REGEX = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)

# Citation regex patterns:
# - doc-card markers starting with "doc-card-" (any character except closing bracket)
# - other markers: numbers and identifiers containing digits with letters, hyphens, underscores
CITATION_INNER_REGEX = r"doc-card-[^\]]+|(?=.*\d)[a-zA-Z0-9_\-]+"
CITATION_PATTERN = rf"\[(?:{CITATION_INNER_REGEX})\]"


def _strip_generated_at(text: str) -> str:
    """
    Remove 'Generated at: ...' line (with or without surrounding asterisks, any date format)
    and normalize whitespace.
    """
    if not text:
        return ""
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        if re.match(r"^\s*[*_]*\s*Generated\s+at\b.*$", stripped, flags=re.IGNORECASE):
            continue
        cleaned_lines.append(line)
    result = "\n".join(cleaned_lines)
    result = re.sub(
        r"[*_]*\s*Generated\s+at\b.*$",
        "",
        result,
        flags=re.IGNORECASE,
    )
    return result.strip()


def _get_date_spans(text: str) -> List[Tuple[int, int]]:
    """Find character spans of date components to ignore from numeric claims."""
    spans: List[Tuple[int, int]] = []
    if not text:
        return spans

    # 1. Fiscal year ranges, e.g. "2025-26", "FY 2025-26", "FY2025-26", "FY 25-26", "2025-2026", "2025/26"
    for m in re.finditer(r"\b(?:FY\s*)?\d{4}\s*[-/–]\s*\d{2,4}\b", text, flags=re.IGNORECASE):
        spans.append((m.start(), m.end()))
    for m in re.finditer(r"\bFY\s*\d{2}\s*[-/–]\s*\d{2}\b", text, flags=re.IGNORECASE):
        spans.append((m.start(), m.end()))
    for m in re.finditer(r"\bFY\s*\d{2,4}\b", text, flags=re.IGNORECASE):
        spans.append((m.start(), m.end()))

    # 2. 1 or 2 digit number adjacent to a month name:
    # Month then Day: "March 31", "March 31st", "March 31,", "Mar 31", "March. 31"
    for m in re.finditer(rf"\b{MONTHS_REGEX}\b\s*\.?\s*,?\s*(\d{{1,2}})(?:st|nd|rd|th)?\b", text, flags=re.IGNORECASE):
        spans.append(m.span(1))

    # Day then Month: "31 March", "31st March", "31st of March", "31 of March"
    for m in re.finditer(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s*(?:of\s+|[-/]\s*)?{MONTHS_REGEX}\b", text, flags=re.IGNORECASE):
        spans.append(m.span(1))

    return spans


def _is_date_number(
    raw_str: str,
    d: decimal.Decimal,
    start_pos: int,
    end_pos: int,
    date_spans: List[Tuple[int, int]],
) -> bool:
    """Return True if number is a 4-digit year (1990-2100) or part of a date/fiscal year."""
    # A 4-digit year from 1990 to 2100 (without comma or decimal)
    if "." not in raw_str and "," not in raw_str and len(raw_str) == 4:
        if 1990 <= d <= 2100 and d == int(d):
            return True

    # Check if number overlaps with any date / fiscal year span
    for s_start, s_end in date_spans:
        if max(start_pos, s_start) < min(end_pos, s_end):
            return True

    return False


def _is_standalone_marker(stmt: str) -> bool:
    """Return True if stmt consists only of citation markers and optional punctuation/whitespace."""
    if not stmt:
        return False
    if not re.search(CITATION_PATTERN, stmt):
        return False
    stripped = re.sub(CITATION_PATTERN, "", stmt).strip()
    return not bool(re.search(r"[a-zA-Z0-9]", stripped))


def _normalize_numeric_spaces(text: str) -> str:
    """Normalize narrow NBSP (U+202F) and NBSP (U+00A0) between digits to commas."""
    if not text:
        return text
    return re.sub(r"(?<=\d)[\u202f\u00a0]+(?=\d)", ",", text)


def _extract_decimals(text: str) -> set:
    """Extract numeric values using (?<![\\w.])\\d[\\d,]*(?:\\.\\d+)? and return as Decimals."""
    results = set()
    if not text:
        return results
    normalized = _normalize_numeric_spaces(text)
    for m in re.finditer(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", normalized):
        raw = m.group(0).replace(",", "")
        try:
            results.add(decimal.Decimal(raw))
        except decimal.InvalidOperation:
            pass
    return results


def _build_grounding_reasons(
    cited_text_unavailable: bool,
    numbers_total: int,
    ungrounded_list: List[str],
    cited_sources: int,
    cov_signal: Optional[float],
    conf_coverage_min: float,
) -> List[Dict[str, str]]:
    """Build diagnostic reasons shared by BGE and MiniLM for numeric grounding and citations."""
    reasons: List[Dict[str, str]] = []

    if cited_text_unavailable:
        reasons.append({"text": "Cited text unavailable for number check", "tone": "warn"})
    elif numbers_total > 0 and len(ungrounded_list) == 0:
        if numbers_total == 1:
            reasons.append({"text": "The number in the answer was found in the cited text", "tone": "ok"})
        else:
            reasons.append({"text": f"All {numbers_total} numbers in the answer were found in the cited text", "tone": "ok"})
    elif numbers_total == 0 and len(ungrounded_list) == 0:
        reasons.append({"text": "No numbers to verify in the answer", "tone": "ok"})

    if cited_sources > 0 and cov_signal is not None:
        pct = int(round(cov_signal * 100))
        if cov_signal >= 1.0:
            reasons.append({"text": "All statements carry citations", "tone": "ok"})
        elif cov_signal >= 0.7:
            reasons.append({"text": f"{pct} percent of statements carry a citation", "tone": "ok"})
        else:
            reasons.append({"text": f"Only {pct} percent of statements carry a citation", "tone": "warn"})

    if cov_signal is not None and cov_signal < conf_coverage_min:
        reasons.append({"text": "Less than half of the statements carry a citation", "tone": "warn"})

    return reasons


def _compute_confidence_impl(
    answer: str,
    question: str,
    citations_map: Optional[Any],
    scores: Optional[Any],
    retrieval_status: Optional[str],
    cached: bool,
    reranker_kind: Optional[str] = None,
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

    is_minilm = str(reranker_kind or "").strip().lower() == "minilm"
    settings = _get_settings()
    conf_low = settings["CONF_LOW_LOGIT"]
    conf_high = settings["CONF_HIGH_LOGIT"]
    conf_support = settings["CONF_SUPPORT_LOGIT"]
    conf_margin_full = settings["CONF_MARGIN_FULL"]
    conf_high_score = settings["CONF_HIGH_SCORE"]
    conf_medium_score = settings["CONF_MEDIUM_SCORE"]
    conf_coverage_min = settings["CONF_COVERAGE_MIN"]

    valid_scores: List[float] = []
    if not is_minilm:
        # Validate scores list for calibrated BGE scoring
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

        # 3. Unscored if scores is None or empty (BGE path)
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
    else:
        best_score = None
        top_score_signal = None
        margin_signal = None
        supporting_chunks = 0

    # --- Signal: s_cov & cited_sources ---
    all_citation_matches = re.findall(rf"\[({CITATION_INNER_REGEX})\]", clean_answer)
    cited_markers: List[str] = []
    for m in all_citation_matches:
        if m not in cited_markers:
            cited_markers.append(m)
    cited_sources = len(cited_markers)
    cited_marker_nums = [m for m in cited_markers if m.isdigit()]
    only_doc_card = (cited_sources > 0 and len(cited_marker_nums) == 0)

    # Pre-process standalone citation marker lines following contiguous list blocks
    raw_lines = clean_answer.split("\n")
    lines = list(raw_lines)
    for i in range(len(lines)):
        s_line = lines[i].strip()
        if _is_standalone_marker(s_line):
            # Look backwards skipping blank lines
            prev_idx = i - 1
            while prev_idx >= 0 and lines[prev_idx].strip() == "":
                prev_idx -= 1
            if prev_idx >= 0 and _is_list_line(lines[prev_idx]):
                # Find contiguous block of list lines ending at prev_idx
                block_start = prev_idx
                while block_start - 1 >= 0 and _is_list_line(lines[block_start - 1]):
                    block_start -= 1
                marker_text = s_line
                for idx in range(block_start, prev_idx + 1):
                    lines[idx] = lines[idx] + " " + marker_text
                lines[i] = ""

    # Split into statements by newline and sentence ends, excluding Markdown heading lines.
    # List lines are treated as one statement each (coverage is per-list-line).
    raw_statements = []
    for line in lines:
        line_s = line.strip()
        if not line_s or _is_heading_line(line_s):
            continue
        if _is_list_line(line_s):
            raw_statements.append(line_s)
        else:
            parts = re.split(r"(?<!\b[A-Z]\.)(?<=[.!?])\s+(?=[A-Z\[])", line_s)
            for p in parts:
                p_clean = p.strip()
                if p_clean:
                    raw_statements.append(p_clean)

    # Merge standalone marker statements into the previous statement (e.g. after a normal paragraph)
    merged_statements: List[str] = []
    for stmt in raw_statements:
        if _is_standalone_marker(stmt):
            if merged_statements:
                merged_statements[-1] = merged_statements[-1] + " " + stmt
            else:
                merged_statements.append(stmt)
        else:
            merged_statements.append(stmt)

    valid_statements = [s for s in merged_statements if len(s) >= 15]
    if not valid_statements:
        if cited_sources > 0:
            s_cov = 1.0
            cov_signal = 1.0
        else:
            s_cov = 0.0
            cov_signal = 0.0
    else:
        cited_stmts = [s for s in valid_statements if re.search(CITATION_PATTERN, s)]
        s_cov = len(cited_stmts) / len(valid_statements)
        cov_signal = round(s_cov, 4)

    # --- Signal: s_num (numeric grounding) ---
    # Extract numbers from question to ignore
    question_decimals = _extract_decimals(clean_question)

    # Collect cited chunk texts from citations_map
    cited_chunk_texts: List[str] = []
    cited_text_unavailable = False

    if only_doc_card:
        if isinstance(citations_map, dict):
            for entry in citations_map.values():
                if isinstance(entry, dict):
                    t = entry.get("text", "")
                    if t:
                        cited_chunk_texts.append(str(t))
                elif isinstance(entry, str) and entry:
                    cited_chunk_texts.append(entry)
        elif isinstance(citations_map, (list, tuple)):
            for item in citations_map:
                if isinstance(item, dict):
                    t = item.get("text", "")
                    if t:
                        cited_chunk_texts.append(str(t))
                elif isinstance(item, str) and item:
                    cited_chunk_texts.append(item)

        if not citations_map or len(cited_chunk_texts) == 0:
            cited_text_unavailable = True
    else:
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
                    elif isinstance(entry, str) and entry:
                        cited_chunk_texts.append(entry)
                for marker in cited_markers:
                    if not marker.isdigit() and marker in citations_map:
                        entry = citations_map[marker]
                        if isinstance(entry, dict):
                            t = entry.get("text", "")
                            if t:
                                cited_chunk_texts.append(str(t))
                        elif isinstance(entry, str) and entry:
                            cited_chunk_texts.append(entry)
            else:
                for entry in citations_map.values():
                    if isinstance(entry, dict):
                        t = entry.get("text", "")
                        if t:
                            cited_chunk_texts.append(str(t))
                    elif isinstance(entry, str) and entry:
                        cited_chunk_texts.append(entry)
        elif isinstance(citations_map, (list, tuple)):
            for item in citations_map:
                if isinstance(item, dict):
                    t = item.get("text", "")
                    if t:
                        cited_chunk_texts.append(str(t))
                elif isinstance(item, str) and item:
                    cited_chunk_texts.append(item)

    # Extract all decimal values from cited chunk texts
    chunk_decimals = set()
    for c_text in cited_chunk_texts:
        chunk_decimals.update(_extract_decimals(c_text))

    # Extract numbers from answer (after stripping citation markers and normalizing NBSP separators)
    answer_no_cits = _normalize_numeric_spaces(re.sub(CITATION_PATTERN, "", clean_answer))
    candidate_numbers = []

    if cited_text_unavailable:
        candidate_numbers = []
        numbers_total = 0
        ungrounded_list: List[str] = []
        grounded_count = 0
        s_num = 1.0
        numbers_ungrounded = []
    else:
        date_spans = _get_date_spans(answer_no_cits)

        for m in re.finditer(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", answer_no_cits):
            raw_str = m.group(0).rstrip(",")
            if not raw_str:
                continue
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

            # Ignore date numbers (years 1990-2100, month days, fiscal year ranges)
            m_start = m.start()
            m_end = m_start + len(raw_str)
            if _is_date_number(raw_str, d, m_start, m_end, date_spans):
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

    if not is_minilm and best_score < conf_low:
        hard_rules_fired = True
        bad_reasons.append(
            {
                "text": "The best matching passage is a weak match",
                "tone": "bad",
            }
        )

    # MiniLM: ignore score thresholds; fail to 'low' on missing citations or ungrounded numbers, else 'unscored'.
    if is_minilm:
        minilm_level = "low" if hard_rules_fired else "unscored"
        minilm_reasons: List[Dict[str, str]] = list(bad_reasons)
        minilm_reasons.extend(
            _build_grounding_reasons(
                cited_text_unavailable=cited_text_unavailable,
                numbers_total=numbers_total,
                ungrounded_list=ungrounded_list,
                cited_sources=cited_sources,
                cov_signal=cov_signal,
                conf_coverage_min=conf_coverage_min,
            )
        )
        minilm_reasons.append(
            {
                "text": "Confidence scoring is not yet calibrated for the MiniLM reranker",
                "tone": "warn",
            }
        )
        return {
            "level": minilm_level,
            "score": None,
            "reasons": minilm_reasons,
            "signals": {
                "top_score": None,
                "margin": None,
                "supporting_chunks": 0,
                "citation_coverage": cov_signal,
                "numbers_total": numbers_total,
                "numbers_ungrounded": numbers_ungrounded,
                "cited_sources": cited_sources,
                "raw_score": None,
            },
            "version": "conf-1",
        }

    # 6. Composite calculation & level determination (BGE)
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
        if cov_signal is not None and cov_signal < conf_coverage_min:
            level = "medium"
        else:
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

    # Numeric grounding reasons (numeric check precedes relevance/support reasons, matching BGE order)
    all_grounding_reasons = _build_grounding_reasons(
        cited_text_unavailable=cited_text_unavailable,
        numbers_total=numbers_total,
        ungrounded_list=ungrounded_list,
        cited_sources=cited_sources,
        cov_signal=cov_signal,
        conf_coverage_min=conf_coverage_min,
    )
    # In BGE, numeric grounding reason comes before top/support reasons, and citation coverage comes after.
    if cited_text_unavailable or len(ungrounded_list) == 0:
        reasons.append(all_grounding_reasons[0])
        cit_reasons = all_grounding_reasons[1:]
    else:
        cit_reasons = all_grounding_reasons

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

    # Citation coverage reasons
    reasons.extend(cit_reasons)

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
    reranker_kind: Optional[str] = None,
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
            reranker_kind=reranker_kind,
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
