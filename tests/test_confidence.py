"""
tests/test_confidence.py — Comprehensive tests for core/confidence.py.

Standalone test suite verifying all 34 specification checks:
1. cached gives verified
2. Refusal phrase and no_candidates give no_evidence
3. scores None gives unscored
4. The 'Generated at' line does not create ungrounded numbers
5. A fully grounded answer with strong scores gives high
6. An ungrounded number gives low and the reason names the number
7. Numbers present in the question are ignored
8. Decimal and comma equivalence (4.3 and 4.30, 1,340 and 1340)
9. No citation markers gives low
10. Best score below -4.0 gives low
11. Threshold boundaries for medium and high with env variable changes
12. A single score gives margin 0.5
13. Garbage input (None, wrong types, empty strings, huge text) never raises
14. Settings are read at call time
15. Hand-written sample with chunk 'Total Revenue 842 711' and scores [5.2, 1.1, -0.5]
16. Unsorted scores sorted descending, best is max, margin never negative
17. Hard rule caps score at CONF_MEDIUM_SCORE - 1, keeping raw_score
18. Defect A: Net profit with date March 31 2026 has numbers_ungrounded empty and coverage 1.0
19. Defect B: Answer ending with Generated at line has the same coverage as without it
20. Defect C: [doc-card-Synthetic_Annual_Report_TestCorp] counts as a citation
21. Defect D: FY 2025-26 and March 31, 2026 create no number claims
22. Defect E: A real ungrounded figure such as 21.9 still forces Low
23. Defect F: Headings excluded and trailing list marker gives coverage 1.0
24. Defect G: Paragraph coverage 0.5 and coverage gate prevents High for < 0.5
25. Defect H: List bullets with trailing sentence and marker applies to sentence only
26. Defect I: Mumbai[doc-card-Savani Financial  Documents] gives coverage 1.0 and cited_sources 1
27. Defect J: Nilesh T. Lakhani with trailing doc-card citation gives coverage 1.0
28. Defect K: Membership number with doc-card filename containing (v2) grounds correctly
29. Defect L: [note] and [some text with spaces] are not citations
30. Defect M: Multi-sentence list item gives coverage 1.0
31. Defect N: Two list lines where only first has marker give coverage 0.5
32. Defect O: Paragraph of 2 sentences with one cited gives coverage 0.5
33. Defect P: List line with two sentences and no marker gives coverage 0.0
34. Defect Q: Numbered list line with two sentences and marker gives coverage 1.0
"""

import os
import sys

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.confidence import compute_confidence


def check_01_cached():
    res = compute_confidence(
        answer="The revenue was 842 crore [1].",
        question="What was the revenue?",
        citations_map={"1": {"text": "842 crore"}},
        scores=[5.0, 3.0],
        retrieval_status=None,
        cached=True,
    )
    assert res["level"] == "verified", f"Expected verified, got {res['level']}"
    assert res["score"] is None, f"Expected None score, got {res['score']}"
    assert res["version"] == "conf-1"
    assert any(
        r["text"] == "Previously confirmed and saved to the shared cache"
        and r["tone"] == "ok"
        for r in res["reasons"]
    )
    assert res["signals"]["top_score"] is None
    assert res["signals"]["margin"] is None
    assert res["signals"]["supporting_chunks"] == 0


def check_02_refusal_and_no_candidates():
    # 2a. retrieval_status == "no_candidates"
    res1 = compute_confidence(
        answer="Some answer here [1].",
        question="What was the revenue?",
        citations_map={"1": {"text": "data"}},
        scores=[5.0],
        retrieval_status="no_candidates",
        cached=False,
    )
    assert res1["level"] == "no_evidence", f"Expected no_evidence, got {res1['level']}"
    assert res1["score"] is None
    assert any(
        r["text"] == "The documents contain no matching information"
        and r["tone"] == "bad"
        for r in res1["reasons"]
    )

    # 2b. Refusal phrase "don't have relevant information"
    res2 = compute_confidence(
        answer="I don't have relevant information to answer this question.",
        question="What was the revenue?",
        citations_map={},
        scores=[2.0],
        retrieval_status=None,
        cached=False,
    )
    assert res2["level"] == "no_evidence", f"Expected no_evidence, got {res2['level']}"
    assert res2["score"] is None

    # 2c. Refusal phrase "do not have relevant information"
    res3 = compute_confidence(
        answer="I do not have relevant information regarding your query.",
        question="What was the revenue?",
        citations_map={},
        scores=[2.0],
        retrieval_status=None,
        cached=False,
    )
    assert res3["level"] == "no_evidence", f"Expected no_evidence, got {res3['level']}"

    # 2d. Refusal phrase "only answers questions about the uploaded"
    res4 = compute_confidence(
        answer="This assistant only answers questions about the uploaded audit/tax documents.",
        question="What was the revenue?",
        citations_map={},
        scores=[2.0],
        retrieval_status=None,
        cached=False,
    )
    assert res4["level"] == "no_evidence", f"Expected no_evidence, got {res4['level']}"


def check_03_scores_none_or_empty():
    # 3a. scores is None
    res1 = compute_confidence(
        answer="The revenue was 842 crore [1].",
        question="What was the revenue?",
        citations_map={"1": {"text": "842"}},
        scores=None,
        retrieval_status=None,
        cached=False,
    )
    assert res1["level"] == "unscored", f"Expected unscored, got {res1['level']}"
    assert res1["score"] is None
    assert any(
        r["text"] == "Retrieval scores were not available for this answer"
        and r["tone"] == "warn"
        for r in res1["reasons"]
    )

    # 3b. scores is empty list
    res2 = compute_confidence(
        answer="The revenue was 842 crore [1].",
        question="What was the revenue?",
        citations_map={"1": {"text": "842"}},
        scores=[],
        retrieval_status=None,
        cached=False,
    )
    assert res2["level"] == "unscored", f"Expected unscored, got {res2['level']}"
    assert res2["score"] is None


def check_04_generated_at_stripped():
    ans = (
        "TestCorp reported total revenue of INR 842 crore [1].\n\n"
        "*Generated at: 2026-11-15 12:13:04 PM IST*"
    )
    chunk = {"1": {"text": "Total Revenue 842 crore"}}
    res = compute_confidence(
        answer=ans,
        question="What was the revenue?",
        citations_map=chunk,
        scores=[5.2, 1.1, -0.5],
        retrieval_status=None,
        cached=False,
    )
    # The timestamps 2026, 11, 15, 12, 13, 04 must NOT appear in ungrounded numbers
    assert res["signals"]["numbers_ungrounded"] == [], (
        f"Expected empty ungrounded numbers, got {res['signals']['numbers_ungrounded']}"
    )
    assert res["signals"]["numbers_total"] == 1, (
        f"Expected 1 number (842), got {res['signals']['numbers_total']}"
    )


def check_05_fully_grounded_high():
    ans = "TestCorp reported total revenue of INR 842 crore and expenses of 500 crore [1]."
    chunk = {"1": {"text": "Total Revenue 842 crore, total expenses 500 crore"}}
    scores = [5.2, 3.5, 2.0]
    res = compute_confidence(
        answer=ans,
        question="What was the revenue and expenses?",
        citations_map=chunk,
        scores=scores,
        retrieval_status=None,
        cached=False,
    )
    assert res["level"] == "high", f"Expected high, got {res['level']}"
    assert res["score"] is not None and res["score"] >= 70, f"Expected score >= 70, got {res['score']}"
    assert res["signals"]["numbers_ungrounded"] == []
    assert res["signals"]["numbers_total"] == 2
    assert res["signals"]["supporting_chunks"] >= 2


def check_06_ungrounded_number_gives_low():
    ans = "TestCorp reported total revenue of INR 9999 crore [1]."
    chunk = {"1": {"text": "Total Revenue 842 crore"}}
    scores = [5.2, 3.5]
    res = compute_confidence(
        answer=ans,
        question="What was the revenue?",
        citations_map=chunk,
        scores=scores,
        retrieval_status=None,
        cached=False,
    )
    assert res["level"] == "low", f"Expected low, got {res['level']}"
    assert "9999" in res["signals"]["numbers_ungrounded"], (
        f"Expected 9999 in ungrounded numbers, got {res['signals']['numbers_ungrounded']}"
    )
    assert any("9999" in r["text"] and r["tone"] == "bad" for r in res["reasons"]), (
        f"Expected a bad reason naming 9999, got {res['reasons']}"
    )
    assert res["score"] <= 39, f"Expected score <= 39, got {res['score']}"
    assert res["signals"]["raw_score"] > 39, f"Expected raw_score > 39, got {res['signals']['raw_score']}"


def check_07_question_numbers_ignored():
    q = "In 2024, did Section 138 require revenue disclosure?"
    ans = "In 2024, Section 138 disclosures showed revenue of 842 crore [1]."
    # Note: 2024 and 138 are in the question, so only 842 is a candidate number to check.
    # The chunk contains 842, but NOT 2024 or 138.
    chunk = {"1": {"text": "Disclosures showed revenue of 842 crore."}}
    scores = [5.0, 3.0]
    res = compute_confidence(
        answer=ans,
        question=q,
        citations_map=chunk,
        scores=scores,
        retrieval_status=None,
        cached=False,
    )
    assert res["signals"]["numbers_total"] == 1, (
        f"Expected numbers_total == 1, got {res['signals']['numbers_total']}"
    )
    assert res["signals"]["numbers_ungrounded"] == [], (
        f"Expected no ungrounded numbers, got {res['signals']['numbers_ungrounded']}"
    )
    assert "2024" not in res["signals"]["numbers_ungrounded"]
    assert "138" not in res["signals"]["numbers_ungrounded"]


def check_08_decimal_and_comma_equivalence():
    ans = "Dividend per share was 4.3 and total shareholders were 1,340, with capital 1,00,000 [1]."
    # Chunk has 4.30, 1340, and 100000
    chunk = {"1": {"text": "Dividend was 4.30 per share with 1340 shareholders and 100000 capital."}}
    scores = [4.5, 2.0]
    res = compute_confidence(
        answer=ans,
        question="What was dividend, shareholders, and capital?",
        citations_map=chunk,
        scores=scores,
        retrieval_status=None,
        cached=False,
    )
    assert res["signals"]["numbers_ungrounded"] == [], (
        f"Expected numbers_ungrounded == [], got {res['signals']['numbers_ungrounded']}"
    )
    assert res["signals"]["numbers_total"] == 3, (
        f"Expected 3 numbers, got {res['signals']['numbers_total']}"
    )
    assert res["level"] in ("high", "medium")


def check_09_no_citations_gives_low():
    ans = "TestCorp reported total revenue of INR 842 crore."
    chunk = {"1": {"text": "Total Revenue 842 crore"}}
    scores = [5.2, 3.5]
    res = compute_confidence(
        answer=ans,
        question="What was the revenue?",
        citations_map=chunk,
        scores=scores,
        retrieval_status=None,
        cached=False,
    )
    assert res["level"] == "low", f"Expected low, got {res['level']}"
    assert any(
        r["text"] == "The answer has no citations" and r["tone"] == "bad"
        for r in res["reasons"]
    ), f"Expected 'The answer has no citations' bad reason, got {res['reasons']}"


def check_10_best_score_below_floor_gives_low():
    ans = "TestCorp reported total revenue of INR 842 crore [1]."
    chunk = {"1": {"text": "Total Revenue 842 crore"}}
    # Best score is -4.5, which is below CONF_LOW_LOGIT (-4.0)
    scores = [-4.5, -6.0]
    res = compute_confidence(
        answer=ans,
        question="What was the revenue?",
        citations_map=chunk,
        scores=scores,
        retrieval_status=None,
        cached=False,
    )
    assert res["level"] == "low", f"Expected low, got {res['level']}"
    assert any(
        r["text"] == "The best matching passage is a weak match" and r["tone"] == "bad"
        for r in res["reasons"]
    ), f"Expected weak match reason, got {res['reasons']}"


def check_11_threshold_boundaries_env_changes():
    ans = "TestCorp reported total revenue of INR 842 crore [1]."
    chunk = {"1": {"text": "Total Revenue 842 crore"}}
    # Scores giving composite around 75 with 2 supporting chunks
    # s_top: 2.0 (approx 0.857), s_margin: (2.0 - 0.5)/2.0 = 0.75, s_support: 2 chunks (1.0), s_cov: 1.0, s_num: 1.0
    # composite ~ 100 * (0.4*0.857 + 0.15*0.75 + 0.15*1.0 + 0.15*1.0 + 0.15*1.0) = 85.5 -> 86
    scores = [2.0, 0.5, -1.0]

    try:
        # Default CONF_HIGH_SCORE = 70
        res_default = compute_confidence(ans, "q", chunk, scores, None, False)
        assert res_default["level"] == "high", f"Expected high, got {res_default['level']}"
        score_val = res_default["score"]

        # Set CONF_HIGH_SCORE above score_val
        os.environ["CONF_HIGH_SCORE"] = str(score_val + 5)
        res_raised_high = compute_confidence(ans, "q", chunk, scores, None, False)
        assert res_raised_high["level"] == "medium", f"Expected medium, got {res_raised_high['level']}"

        # Set CONF_MEDIUM_SCORE above score_val as well
        os.environ["CONF_MEDIUM_SCORE"] = str(score_val + 5)
        res_raised_med = compute_confidence(ans, "q", chunk, scores, None, False)
        assert res_raised_med["level"] == "low", f"Expected low, got {res_raised_med['level']}"
    finally:
        os.environ.pop("CONF_HIGH_SCORE", None)
        os.environ.pop("CONF_MEDIUM_SCORE", None)


def check_12_single_score_margin():
    ans = "Total revenue was 842 crore [1]."
    chunk = {"1": {"text": "Total Revenue 842 crore"}}
    scores = [4.0]
    res = compute_confidence(ans, "q", chunk, scores, None, False)
    assert res["signals"]["margin"] == 0.5, (
        f"Expected margin == 0.5 for single score, got {res['signals']['margin']}"
    )


def check_13_garbage_input_never_raises():
    garbage_cases = [
        (None, None, None, None, None, False),
        ("", "", {}, [], "", False),
        (12345, ["invalid"], "not_a_dict", "not_a_list", 123, "not_bool"),
        ("huge text " * 50000, "question", {}, [1.0], None, False),
        (None, "q", {"1": None}, [None, "invalid"], None, False),
        ("Answer [1]", "q", None, [float("nan"), float("inf")], None, False),
        ("Answer [1]", "q", {"1": {"text": None}}, [5.0], None, False),
        ("Answer [99]", "q", {"1": {"text": "abc"}}, [5.0], None, False),
        ("[][][]", "", {}, [1.0], None, False),
        ("123", "456", None, [1.0], None, False),
    ]

    for args in garbage_cases:
        res = compute_confidence(*args)
        assert isinstance(res, dict), f"Failed for {args[:2]}: result is not dict"
        assert "level" in res
        assert "score" in res
        assert "reasons" in res
        assert "signals" in res
        assert "version" in res
        assert res["version"] == "conf-1"


def check_14_settings_read_at_call_time():
    ans = "Grounded statement with figures 842 [1]."
    chunk = {"1": {"text": "Grounded statement with figures 842."}}
    scores = [-2.0, -5.0]

    try:
        # Default: CONF_LOW_LOGIT = -4.0. -2.0 is above -4.0.
        res1 = compute_confidence(ans, "q", chunk, scores, None, False)
        assert not any(
            r["text"] == "The best matching passage is a weak match"
            for r in res1["reasons"]
        ), "Did not expect weak match reason under default -4.0"

        # Change at call time: CONF_LOW_LOGIT = -1.0. -2.0 is below -1.0.
        os.environ["CONF_LOW_LOGIT"] = "-1.0"
        res2 = compute_confidence(ans, "q", chunk, scores, None, False)
        assert res2["level"] == "low", f"Expected low after setting CONF_LOW_LOGIT=-1.0, got {res2['level']}"
        assert any(
            r["text"] == "The best matching passage is a weak match"
            for r in res2["reasons"]
        ), "Expected weak match reason after setting CONF_LOW_LOGIT=-1.0"
    finally:
        os.environ.pop("CONF_LOW_LOGIT", None)

    # After cleanup, call again and verify default applies
    res3 = compute_confidence(ans, "q", chunk, scores, None, False)
    assert not any(
        r["text"] == "The best matching passage is a weak match"
        for r in res3["reasons"]
    ), "Expected default -4.0 after env pop"


def check_15_hand_written_sample():
    ans = "TestCorp reported total revenue of INR 842 crore [1]."
    citations_map = {"1": {"text": "Total Revenue 842 711"}}
    scores = [5.2, 1.1, -0.5]
    res = compute_confidence(
        answer=ans,
        question="What was TestCorp revenue?",
        citations_map=citations_map,
        scores=scores,
        retrieval_status=None,
        cached=False,
    )
    assert res["level"] in ("high", "medium"), (
        f"Expected level 'high' or 'medium', got {res['level']}"
    )
    assert res["signals"]["numbers_ungrounded"] == [], (
        f"Expected numbers_ungrounded == [], got {res['signals']['numbers_ungrounded']}"
    )
    assert res["signals"]["numbers_total"] == 1
    assert res["signals"]["top_score"] == 5.2
    assert res["signals"]["supporting_chunks"] == 2
    assert res["signals"]["cited_sources"] == 1


def check_16_unsorted_scores_descending_and_non_negative_margin():
    ans = "TestCorp reported total revenue of INR 842 crore [1]."
    chunk = {"1": {"text": "Total Revenue 842 crore"}}

    # 1. scores [0.8, 2.3, 1.1] give best 2.3 and margin 1.2
    res = compute_confidence(
        answer=ans,
        question="What was revenue?",
        citations_map=chunk,
        scores=[0.8, 2.3, 1.1],
        retrieval_status=None,
        cached=False,
    )
    assert res["signals"]["top_score"] == 2.3, (
        f"Expected top_score 2.3, got {res['signals']['top_score']}"
    )
    assert res["signals"]["margin"] == 1.2, (
        f"Expected margin 1.2, got {res['signals']['margin']}"
    )

    # 2. Check all permutations: margin is never negative for any input order
    import itertools
    for perm in itertools.permutations([0.8, 2.3, 1.1]):
        r = compute_confidence(ans, "q", chunk, list(perm), None, False)
        assert r["signals"]["top_score"] == 2.3, f"Failed for perm {perm}: top_score {r['signals']['top_score']}"
        assert r["signals"]["margin"] == 1.2, f"Failed for perm {perm}: margin {r['signals']['margin']}"
        assert r["signals"]["margin"] >= 0.0, f"Margin negative for perm {perm}"

    # Also test larger unsorted lists with negative numbers
    unsorted_large = [-5.0, 4.2, -1.0, 3.0, 0.5, 2.0]
    r_large = compute_confidence(ans, "q", chunk, unsorted_large, None, False)
    assert r_large["signals"]["top_score"] == 4.2
    assert r_large["signals"]["margin"] == round(4.2 - 3.0, 4)
    assert r_large["signals"]["margin"] >= 0.0
    # Supporting passages counted on first 5 of sorted: [4.2, 3.0, 2.0, 0.5, -1.0] -> 4 passages >= 0.0
    assert r_large["signals"]["supporting_chunks"] == 4


def check_17_hard_rule_score_cap_and_raw_score():
    ans = "TestCorp reported total revenue of INR 9999 crore [1]."
    chunk = {"1": {"text": "Total Revenue 842 crore"}}
    scores = [5.2, 3.5]
    res = compute_confidence(
        answer=ans,
        question="What was revenue?",
        citations_map=chunk,
        scores=scores,
        retrieval_status=None,
        cached=False,
    )
    # Hard rule (ungrounded number 9999) forces level "low"
    assert res["level"] == "low", f"Expected level 'low', got {res['level']}"
    # Default CONF_MEDIUM_SCORE is 40; cap is CONF_MEDIUM_SCORE - 1 = 39
    assert res["score"] is not None and res["score"] <= 39, (
        f"Expected score <= 39, got {res['score']}"
    )
    assert res["signals"]["raw_score"] is not None and res["signals"]["raw_score"] > 39, (
        f"Expected raw_score > 39, got {res['signals']['raw_score']}"
    )

    # Test with custom CONF_MEDIUM_SCORE
    try:
        os.environ["CONF_MEDIUM_SCORE"] = "50"
        res_custom = compute_confidence(ans, "q", chunk, scores, None, False)
        assert res_custom["score"] <= 49, f"Expected score <= 49, got {res_custom['score']}"
        assert res_custom["signals"]["raw_score"] > 49
    finally:
        os.environ.pop("CONF_MEDIUM_SCORE", None)

    # Test hard rule "no citations" also caps score
    ans_no_cit = "TestCorp reported total revenue of INR 842 crore."
    res_no_cit = compute_confidence(ans_no_cit, "q", chunk, scores, None, False)
    assert res_no_cit["level"] == "low"
    assert res_no_cit["score"] <= 39
    assert res_no_cit["signals"]["raw_score"] > 39


def check_18_defect_a_net_profit_date_and_coverage():
    ans = "Net profit after tax was INR 96 crore for the year ended March 31 2026. [1]"
    chunk = {"1": {"text": "Net profit after tax was 96 crore."}}
    scores = [5.0, 3.0]
    res = compute_confidence(
        answer=ans,
        question="What was net profit?",
        citations_map=chunk,
        scores=scores,
        retrieval_status=None,
        cached=False,
    )
    assert res["signals"]["numbers_ungrounded"] == [], (
        f"Expected numbers_ungrounded == [], got {res['signals']['numbers_ungrounded']}"
    )
    assert res["signals"]["citation_coverage"] == 1.0, (
        f"Expected coverage 1.0, got {res['signals']['citation_coverage']}"
    )


def check_19_defect_b_generated_at_same_coverage():
    ans_without = "TestCorp reported total revenue of INR 842 crore for FY 2025-26. [1]"
    chunk = {"1": {"text": "Total Revenue 842 crore"}}
    scores = [5.0, 3.0]
    res_without = compute_confidence(
        answer=ans_without,
        question="What was revenue?",
        citations_map=chunk,
        scores=scores,
        retrieval_status=None,
        cached=False,
    )

    generated_at_footers = [
        "\n\n*Generated at: 2026-11-15 12:13:04 PM IST*",
        "\n*Generated at: 2026-11-15*",
        "\nGenerated at: 2026-11-15 12:13:04 PM IST",
        "\n*Generated at 15 November 2026*",
        "\n**Generated at:** 2026-11-15 12:13:04 PM IST",
    ]
    for footer in generated_at_footers:
        ans_with = ans_without + footer
        res_with = compute_confidence(
            answer=ans_with,
            question="What was revenue?",
            citations_map=chunk,
            scores=scores,
            retrieval_status=None,
            cached=False,
        )
        assert res_with["signals"]["citation_coverage"] == res_without["signals"]["citation_coverage"], (
            f"Coverage mismatch for footer {footer!r}: with={res_with['signals']['citation_coverage']} "
            f"vs without={res_without['signals']['citation_coverage']}"
        )


def check_20_defect_c_doc_card_citation():
    # 20a. doc-card marker counts as a citation
    ans = "Annual report details. [doc-card-Synthetic_Annual_Report_TestCorp]"
    scores = [4.5, 2.0]
    res = compute_confidence(
        answer=ans,
        question="Tell me about TestCorp",
        citations_map={},
        scores=scores,
        retrieval_status=None,
        cached=False,
    )
    assert res["signals"]["cited_sources"] == 1, (
        f"Expected cited_sources == 1, got {res['signals']['cited_sources']}"
    )
    assert res["signals"]["citation_coverage"] == 1.0, (
        f"Expected coverage 1.0, got {res['signals']['citation_coverage']}"
    )
    assert not any(
        r["text"] == "The answer has no citations" for r in res["reasons"]
    ), f"Did not expect 'no citations' reason: {res['reasons']}"

    # 20b. Numbers with empty citations_map are ignored with warn reason
    ans_num = "Revenue was 842 crore for FY 2025-26. [doc-card-Synthetic_Annual_Report_TestCorp]"
    res_empty_map = compute_confidence(
        answer=ans_num,
        question="What was revenue?",
        citations_map={},
        scores=scores,
        retrieval_status=None,
        cached=False,
    )
    assert res_empty_map["signals"]["numbers_ungrounded"] == []
    assert any(
        r["text"] == "Cited text unavailable for number check" and r["tone"] == "warn"
        for r in res_empty_map["reasons"]
    ), f"Expected 'Cited text unavailable for number check' warn reason, got {res_empty_map['reasons']}"
    assert res_empty_map["level"] != "low", f"Expected not low, got {res_empty_map['level']}"

    # 20c. Numbers with populated citations_map are grounded against all entries
    citations_map_pop = {"chunk_01": {"text": "Total revenue 842 crore"}}
    res_pop_map = compute_confidence(
        answer=ans_num,
        question="What was revenue?",
        citations_map=citations_map_pop,
        scores=scores,
        retrieval_status=None,
        cached=False,
    )
    assert res_pop_map["signals"]["numbers_ungrounded"] == []
    assert res_pop_map["signals"]["numbers_total"] == 1
    assert res_pop_map["level"] in ("high", "medium")


def check_21_defect_d_dates_create_no_number_claims():
    ans = "The annual figures for FY 2025-26 as of March 31, 2026. [1]"
    chunk = {"1": {"text": "Some text without numbers"}}
    scores = [4.0, 2.0]
    res = compute_confidence(
        answer=ans,
        question="What are the dates?",
        citations_map=chunk,
        scores=scores,
        retrieval_status=None,
        cached=False,
    )
    assert res["signals"]["numbers_total"] == 0, (
        f"Expected numbers_total == 0, got {res['signals']['numbers_total']}"
    )
    assert res["signals"]["numbers_ungrounded"] == [], (
        f"Expected numbers_ungrounded == [], got {res['signals']['numbers_ungrounded']}"
    )


def check_22_defect_e_ungrounded_figure_forces_low():
    ans = "EBITDA margin was 21.9 percent for FY 2025-26. [1]"
    chunk = {"1": {"text": "Revenue was 842 crore for FY 2025-26."}}
    scores = [5.0, 3.5]
    res = compute_confidence(
        answer=ans,
        question="What was EBITDA margin?",
        citations_map=chunk,
        scores=scores,
        retrieval_status=None,
        cached=False,
    )
    assert res["level"] == "low", f"Expected level 'low', got {res['level']}"
    assert "21.9" in res["signals"]["numbers_ungrounded"], (
        f"Expected '21.9' in numbers_ungrounded, got {res['signals']['numbers_ungrounded']}"
    )
    assert any("21.9" in r["text"] and r["tone"] == "bad" for r in res["reasons"])
    assert res["score"] <= 39


def check_23_headings_and_list_marker_coverage_1_0():
    # 23a. Heading excluded, each bullet cited -> coverage 1.0
    ans1 = (
        "### Key Audit Matters\n"
        "- Revenue recognition on long-term fixed-price contracts, given the judgment involved. [1]\n"
        "- Valuation of deferred tax assets, given reliance on projected income. [1]"
    )
    res1 = compute_confidence(
        answer=ans1,
        question="What were the key audit matters?",
        citations_map={"1": {"text": "Revenue recognition long-term contracts deferred tax assets"}},
        scores=[4.5, 2.0],
        retrieval_status=None,
        cached=False,
    )
    assert res1["signals"]["citation_coverage"] == 1.0, (
        f"Expected coverage 1.0 for ans1, got {res1['signals']['citation_coverage']}"
    )

    # 23b. Contiguous list followed by standalone marker line -> coverage 1.0
    ans2 = (
        "- GST demand disputes: INR 18.6 crore\n"
        "- Income-tax demand disputes: INR 2.8 crore\n"
        "- Bank guarantees: INR 1.0 crore\n\n"
        "[1]"
    )
    chunk2 = {"1": {"text": "GST demand disputes 18.6 crore, Income-tax demand 2.8 crore, Bank guarantees 1.0 crore"}}
    res2 = compute_confidence(
        answer=ans2,
        question="What makes up contingent liabilities?",
        citations_map=chunk2,
        scores=[4.5, 2.0],
        retrieval_status=None,
        cached=False,
    )
    assert res2["signals"]["citation_coverage"] == 1.0, (
        f"Expected coverage 1.0 for ans2, got {res2['signals']['citation_coverage']}"
    )


def check_24_paragraph_coverage_and_coverage_gate():
    # 24a. Two sentences where only one has a marker -> coverage 0.5
    ans_2s = (
        "Total revenue for the fiscal year was 842 crore. "
        "Net profit after tax reached 96 crore. [1]"
    )
    chunk = {"1": {"text": "Total revenue 842 crore, Net profit 96 crore"}}
    res_2s = compute_confidence(
        answer=ans_2s,
        question="What was revenue and profit?",
        citations_map=chunk,
        scores=[5.0, 3.0],
        retrieval_status=None,
        cached=False,
    )
    assert res_2s["signals"]["citation_coverage"] == 0.5, (
        f"Expected coverage 0.5, got {res_2s['signals']['citation_coverage']}"
    )

    # 24b. 1 of 3 sentences cited gives coverage < 0.5 and cannot be High even with strong scores
    ans_3s = (
        "Total revenue for the fiscal year was 842 crore. "
        "Operating expenses stood at 500 crore. "
        "Net profit after tax reached 96 crore. [1]"
    )
    chunk3 = {"1": {"text": "Total revenue 842 crore, expenses 500 crore, Net profit 96 crore"}}
    strong_scores = [5.5, 3.8, 2.5]
    res_3s = compute_confidence(
        answer=ans_3s,
        question="What were the financial results?",
        citations_map=chunk3,
        scores=strong_scores,
        retrieval_status=None,
        cached=False,
    )
    cov_3s = res_3s["signals"]["citation_coverage"]
    assert cov_3s is not None and cov_3s < 0.5, (
        f"Expected coverage < 0.5, got {cov_3s}"
    )
    assert res_3s["level"] == "medium", (
        f"Expected level 'medium' due to coverage gate, got {res_3s['level']}"
    )
    assert any(
        r["text"] == "Less than half of the statements carry a citation"
        for r in res_3s["reasons"]
    ), f"Expected 'Less than half of the statements carry a citation' in reasons: {res_3s['reasons']}"


def check_25_list_bullets_with_trailing_sentence_and_marker():
    ans_c = (
        "- Revenue recognition policies are applied consistently.\n"
        "- Valuation of deferred tax assets follows standard norms.\n"
        "- Contingent liabilities are reviewed each quarter.\n\n"
        "The statutory auditor concurred with these disclosures.\n\n"
        "[1]"
    )
    chunk_c = {"1": {"text": "The statutory auditor concurred with these disclosures."}}
    res_c = compute_confidence(
        answer=ans_c,
        question="What are the accounting policies?",
        citations_map=chunk_c,
        scores=[4.0, 2.0],
        retrieval_status=None,
        cached=False,
    )
    # 3 bullets uncited, 1 sentence cited -> coverage = 1 / 4 = 0.25
    assert res_c["signals"]["citation_coverage"] == 0.25, (
        f"Expected coverage 0.25, got {res_c['signals']['citation_coverage']}"
    )


def check_26_defect_i_mumbai_doc_card():
    # a. "Mumbai[doc-card-Savani Financial  Documents]" gives coverage 1.0 and cited_sources 1.
    res = compute_confidence(
        answer="Mumbai[doc-card-Savani Financial  Documents]",
        question="In which city was the audit report signed?",
        citations_map={},
        scores=[4.5, 2.0],
        retrieval_status=None,
        cached=False,
    )
    assert res["signals"]["citation_coverage"] == 1.0, (
        f"Expected coverage 1.0, got {res['signals']['citation_coverage']}"
    )
    assert res["signals"]["cited_sources"] == 1, (
        f"Expected cited_sources == 1, got {res['signals']['cited_sources']}"
    )


def check_27_defect_j_auditor_initial_doc_card_coverage():
    # b. "The statutory auditor is **Nilesh Lakhani & Associates**, with
    # **Nilesh T. Lakhani** as the signing partner. [doc-card-Savani Financial  Documents]" gives coverage 1.0.
    ans = (
        "The statutory auditor is **Nilesh Lakhani & Associates**, with "
        "**Nilesh T. Lakhani** as the signing partner. [doc-card-Savani Financial  Documents]"
    )
    res = compute_confidence(
        answer=ans,
        question="Who is the statutory auditor?",
        citations_map={},
        scores=[4.5, 2.0],
        retrieval_status=None,
        cached=False,
    )
    assert res["signals"]["citation_coverage"] == 1.0, (
        f"Expected coverage 1.0, got {res['signals']['citation_coverage']}"
    )
    assert res["signals"]["cited_sources"] == 1, (
        f"Expected cited_sources == 1, got {res['signals']['cited_sources']}"
    )


def check_28_defect_k_membership_number_doc_card_grounding():
    # c. "The membership number is 047459 [doc-card-Some File (v2).pdf]" with
    # citations_map text containing "047459" gives numbers_ungrounded empty and level not low;
    # with a citations_map that does not contain it, level is low.
    ans = "The membership number is 047459 [doc-card-Some File (v2).pdf]"

    # Grounded case: citations_map contains "047459"
    map_with_num = {"1": {"text": "The membership number of the signing partner is 047459."}}
    res_grounded = compute_confidence(
        answer=ans,
        question="What is the membership number?",
        citations_map=map_with_num,
        scores=[4.5, 2.0],
        retrieval_status=None,
        cached=False,
    )
    assert res_grounded["signals"]["numbers_ungrounded"] == [], (
        f"Expected numbers_ungrounded empty, got {res_grounded['signals']['numbers_ungrounded']}"
    )
    assert res_grounded["level"] != "low", (
        f"Expected level not low, got {res_grounded['level']}"
    )

    # Ungrounded case: citations_map does not contain "047459"
    map_without_num = {"1": {"text": "Signed by proprietor at Mumbai."}}
    res_ungrounded = compute_confidence(
        answer=ans,
        question="What is the membership number?",
        citations_map=map_without_num,
        scores=[4.5, 2.0],
        retrieval_status=None,
        cached=False,
    )
    assert "047459" in res_ungrounded["signals"]["numbers_ungrounded"], (
        f"Expected 047459 in numbers_ungrounded, got {res_ungrounded['signals']['numbers_ungrounded']}"
    )
    assert res_ungrounded["level"] == "low", (
        f"Expected level low, got {res_ungrounded['level']}"
    )


def check_29_defect_l_non_citations_rejected():
    # d. "[note]" and "[some text with spaces]" are not citations.
    # d1. Sentence with "[note]"
    res_note = compute_confidence(
        answer="Refer to disclosures [note].",
        question="Where are the disclosures?",
        citations_map={"1": {"text": "Refer to disclosures."}},
        scores=[4.5, 2.0],
        retrieval_status=None,
        cached=False,
    )
    assert res_note["signals"]["cited_sources"] == 0, (
        f"Expected cited_sources == 0 for [note], got {res_note['signals']['cited_sources']}"
    )
    assert res_note["level"] == "low", f"Expected level low, got {res_note['level']}"
    assert any(r["text"] == "The answer has no citations" for r in res_note["reasons"])

    # d2. Sentence with "[some text with spaces]"
    res_spaces = compute_confidence(
        answer="Refer to disclosures [some text with spaces].",
        question="Where are the disclosures?",
        citations_map={"1": {"text": "Refer to disclosures."}},
        scores=[4.5, 2.0],
        retrieval_status=None,
        cached=False,
    )
    assert res_spaces["signals"]["cited_sources"] == 0, (
        f"Expected cited_sources == 0 for [some text with spaces], got {res_spaces['signals']['cited_sources']}"
    )
    assert res_spaces["level"] == "low", f"Expected level low, got {res_spaces['level']}"
    assert any(r["text"] == "The answer has no citations" for r in res_spaces["reasons"])

    # d3. Bare "[note]"
    res_bare_note = compute_confidence(
        answer="[note]",
        question="Question?",
        citations_map={},
        scores=[4.5, 2.0],
        retrieval_status=None,
        cached=False,
    )
    assert res_bare_note["signals"]["cited_sources"] == 0
    assert res_bare_note["level"] == "low"

    # d4. Bare "[some text with spaces]"
    res_bare_spaces = compute_confidence(
        answer="[some text with spaces]",
        question="Question?",
        citations_map={},
        scores=[4.5, 2.0],
        retrieval_status=None,
        cached=False,
    )
    assert res_bare_spaces["signals"]["cited_sources"] == 0
    assert res_bare_spaces["level"] == "low"


def check_30_defect_m_multi_sentence_list_item_coverage_1_0():
    # a. "- The fee was paid in cash. It was approved by the board. [1]" gives coverage 1.0.
    res = compute_confidence(
        answer="- The fee was paid in cash. It was approved by the board. [1]",
        question="How was the fee paid?",
        citations_map={"1": {"text": "The fee was paid in cash. It was approved by the board."}},
        scores=[4.5, 2.0],
        retrieval_status=None,
        cached=False,
    )
    cov = res["signals"]["citation_coverage"]
    assert cov == 1.0, f"Expected coverage 1.0 for multi-sentence list item with [1], got {cov}"


def check_31_defect_n_two_list_lines_one_marker_coverage_0_5():
    # b. Two list lines where only the first has a marker give coverage 0.5.
    res = compute_confidence(
        answer="- The fee was paid in cash. It was approved by the board. [1]\n- The second line is another item without citation.",
        question="What are the details?",
        citations_map={"1": {"text": "The fee was paid in cash."}},
        scores=[4.5, 2.0],
        retrieval_status=None,
        cached=False,
    )
    cov = res["signals"]["citation_coverage"]
    assert cov == 0.5, f"Expected coverage 0.5 for two list lines with one cited, got {cov}"


def check_32_defect_o_paragraph_two_sentences_one_cited_coverage_0_5():
    # c. A paragraph of 2 sentences with one cited still gives 0.5.
    res = compute_confidence(
        answer="The fee was paid in cash [1]. It was approved by the board of directors later.",
        question="How was the fee paid?",
        citations_map={"1": {"text": "The fee was paid in cash."}},
        scores=[4.5, 2.0],
        retrieval_status=None,
        cached=False,
    )
    cov = res["signals"]["citation_coverage"]
    assert cov == 0.5, f"Expected coverage 0.5 for 2-sentence paragraph with one cited, got {cov}"


def check_33_defect_p_list_line_two_sentences_no_marker_coverage_0_0():
    # d. A list line with two sentences and no marker gives coverage 0.0.
    res = compute_confidence(
        answer="- The fee was paid in cash. It was approved by the board of directors.",
        question="How was the fee paid?",
        citations_map={},
        scores=[4.5, 2.0],
        retrieval_status=None,
        cached=False,
    )
    cov = res["signals"]["citation_coverage"]
    assert cov == 0.0, f"Expected coverage 0.0 for list line with no marker, got {cov}"


def check_34_defect_q_numbered_list_two_sentences_marker_coverage_1_0():
    # e. "1. First point. More detail. [1]" gives coverage 1.0.
    res = compute_confidence(
        answer="1. First point. More detail. [1]",
        question="What are the points?",
        citations_map={"1": {"text": "First point. More detail."}},
        scores=[4.5, 2.0],
        retrieval_status=None,
        cached=False,
    )
    cov = res["signals"]["citation_coverage"]
    assert cov == 1.0, f"Expected coverage 1.0 for numbered list line with [1], got {cov}"


def check_35_nbsp_and_nnbsp_number_grounding():
    # Grounded numbers with U+202F (narrow NBSP) and U+00A0 (NBSP) must match comma-grouped source text
    for sep in ("\u202f", "\u00a0"):
        ans = f"Operating cost was 552{sep}991 and total was 1{sep}057{sep}659 [1]."
        res = compute_confidence(
            answer=ans,
            question="What were the costs?",
            citations_map={"1": {"text": "Operating cost 552,991; Total 1,057,659."}},
            scores=[5.0, 2.0],
            retrieval_status=None,
            cached=False,
        )
        assert res["level"] == "high", f"Expected high for sep={sep!r}, got {res}"
        assert res["signals"]["numbers_ungrounded"] == []
        assert res["signals"]["numbers_total"] == 2

    # Mixed: NBSP in source chunk grounded against comma in answer, plus Indian lakh grouping
    res_lakh = compute_confidence(
        answer="Reserve balance stood at 1,00,000 [1].",
        question="What was the reserve balance?",
        citations_map={"1": {"text": "Reserve balance 1\u202f00\u202f000 on closing date."}},
        scores=[5.0, 2.0],
        retrieval_status=None,
        cached=False,
    )
    assert res_lakh["level"] == "high", f"Expected high for lakh grouping, got {res_lakh}"
    assert res_lakh["signals"]["numbers_ungrounded"] == []

    res_ans_lakh = compute_confidence(
        answer="Reserve balance stood at 1\u202f00\u202f000 [1].",
        question="What was the reserve balance?",
        citations_map={"1": {"text": "Reserve balance 1,00,000 on closing date."}},
        scores=[5.0, 2.0],
        retrieval_status=None,
        cached=False,
    )
    assert res_ans_lakh["level"] == "high", f"Expected high for ans lakh grouping, got {res_ans_lakh}"
    assert res_ans_lakh["signals"]["numbers_ungrounded"] == []

    # Question number containing U+202F is recognized as appearing in the question
    res_q = compute_confidence(
        answer="For the threshold 552\u202f991, the status is approved [1].",
        question="Check status for 552\u202f991",
        citations_map={"1": {"text": "Threshold status: approved."}},
        scores=[5.0, 2.0],
        retrieval_status=None,
        cached=False,
    )
    assert res_q["level"] == "high", f"Expected question number with NBSP ignored, got {res_q}"

    # Wrong numbers with U+202F / U+00A0 must still fail as ungrounded ("low")
    for sep in ("\u202f", "\u00a0"):
        res_bad = compute_confidence(
            answer=f"Operating cost was 552{sep}992 and total was 1{sep}057{sep}659 [1].",
            question="What were the costs?",
            citations_map={"1": {"text": "Operating cost 552,991; Total 1,057,659."}},
            scores=[5.0, 2.0],
            retrieval_status=None,
            cached=False,
        )
        assert res_bad["level"] == "low", f"Wrong NBSP number must stay low, got {res_bad}"
        assert res_bad["signals"]["numbers_ungrounded"] == ["552,992"], f"Got {res_bad['signals']}"
        assert any(
            r["text"] == "Number 552,992 was not found in the cited text" and r["tone"] == "bad"
            for r in res_bad["reasons"]
        ), f"Unexpected reasons: {res_bad['reasons']}"


CHECKS = [
    (1, "cached gives verified", check_01_cached),
    (2, "Refusal phrase and no_candidates give no_evidence", check_02_refusal_and_no_candidates),
    (3, "scores None gives unscored", check_03_scores_none_or_empty),
    (4, "The 'Generated at' line does not create ungrounded numbers", check_04_generated_at_stripped),
    (5, "A fully grounded answer with strong scores gives high", check_05_fully_grounded_high),
    (6, "An ungrounded number gives low and the reason names the number", check_06_ungrounded_number_gives_low),
    (7, "Numbers present in the question are ignored", check_07_question_numbers_ignored),
    (8, "Decimal and comma equivalence (4.3 and 4.30, 1,340 and 1340)", check_08_decimal_and_comma_equivalence),
    (9, "No citation markers gives low", check_09_no_citations_gives_low),
    (10, "Best score below -4.0 gives low", check_10_best_score_below_floor_gives_low),
    (11, "Threshold boundaries for medium and high with env variable changes", check_11_threshold_boundaries_env_changes),
    (12, "A single score gives margin 0.5", check_12_single_score_margin),
    (13, "Garbage input (None, wrong types, empty strings, huge text) never raises", check_13_garbage_input_never_raises),
    (14, "Settings are read at call time", check_14_settings_read_at_call_time),
    (15, "Hand-written sample with chunk 'Total Revenue 842 711' and scores [5.2, 1.1, -0.5]", check_15_hand_written_sample),
    (16, "Unsorted scores sorted descending, best is max, margin never negative", check_16_unsorted_scores_descending_and_non_negative_margin),
    (17, "Hard rule caps score at CONF_MEDIUM_SCORE - 1, keeping raw_score", check_17_hard_rule_score_cap_and_raw_score),
    (18, "Defect A: Net profit with date March 31 2026 has numbers_ungrounded empty and coverage 1.0", check_18_defect_a_net_profit_date_and_coverage),
    (19, "Defect B: Answer ending with Generated at line has the same coverage as without it", check_19_defect_b_generated_at_same_coverage),
    (20, "Defect C: [doc-card-Synthetic_Annual_Report_TestCorp] counts as a citation", check_20_defect_c_doc_card_citation),
    (21, "Defect D: FY 2025-26 and March 31, 2026 create no number claims", check_21_defect_d_dates_create_no_number_claims),
    (22, "Defect E: A real ungrounded figure such as 21.9 still forces Low", check_22_defect_e_ungrounded_figure_forces_low),
    (23, "Defect F: Headings excluded and trailing list marker gives coverage 1.0", check_23_headings_and_list_marker_coverage_1_0),
    (24, "Defect G: Paragraph coverage 0.5 and coverage gate prevents High for < 0.5", check_24_paragraph_coverage_and_coverage_gate),
    (25, "Defect H: List bullets with trailing sentence and marker applies to sentence only", check_25_list_bullets_with_trailing_sentence_and_marker),
    (26, "Defect I: Mumbai[doc-card-Savani Financial  Documents] gives coverage 1.0 and cited_sources 1", check_26_defect_i_mumbai_doc_card),
    (27, "Defect J: Nilesh T. Lakhani with trailing doc-card citation gives coverage 1.0", check_27_defect_j_auditor_initial_doc_card_coverage),
    (28, "Defect K: Membership number with doc-card filename containing (v2) grounds correctly", check_28_defect_k_membership_number_doc_card_grounding),
    (29, "Defect L: [note] and [some text with spaces] are not citations", check_29_defect_l_non_citations_rejected),
    (30, "Defect M: Multi-sentence list item gives coverage 1.0", check_30_defect_m_multi_sentence_list_item_coverage_1_0),
    (31, "Defect N: Two list lines where only first has marker give coverage 0.5", check_31_defect_n_two_list_lines_one_marker_coverage_0_5),
    (32, "Defect O: Paragraph of 2 sentences with one cited gives coverage 0.5", check_32_defect_o_paragraph_two_sentences_one_cited_coverage_0_5),
    (33, "Defect P: List line with two sentences and no marker gives coverage 0.0", check_33_defect_p_list_line_two_sentences_no_marker_coverage_0_0),
    (34, "Defect Q: Numbered list line with two sentences and marker gives coverage 1.0", check_34_defect_q_numbered_list_two_sentences_marker_coverage_1_0),
    (35, "Narrow NBSP (U+202F) and NBSP (U+00A0) inside numbers ground cleanly while wrong numbers still fail", check_35_nbsp_and_nnbsp_number_grounding),
]


def main():
    passed = 0
    failed = 0

    print("=" * 70)
    print(f"AuditMind Confidence Badge Test Suite ({len(CHECKS)} Checks)")
    print("=" * 70)

    for num, name, fn in CHECKS:
        try:
            fn()
            print(f"PASS - Check {num:02d}: {name}")
            passed += 1
        except Exception as exc:
            print(f"FAIL - Check {num:02d}: {name}")
            print(f"       Error: {type(exc).__name__}: {exc}")
            failed += 1

    print("=" * 70)
    print(f"Summary: {passed} passed, {failed} failed out of {len(CHECKS)} checks.")
    print("=" * 70)

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
