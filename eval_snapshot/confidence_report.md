# AuditMind Confidence Badge Calibration Report

*Generated at: 2026-11-16 15:09:02*

## 1. Executive Summary
- **Total Questions Evaluated**: 29
- **Breakdown**: 20 Fact, 3 Derived, 6 Refusal
- **Recommended Setting**: `CONF_HIGH_SCORE = 65`, `CONF_MEDIUM_SCORE = 60`
- **Safety Performance**: 0 wrong answers at High, 0 wrong answers at Med/High
- **Fact Coverage at High**: 20 / 20 correct facts achieved High

## 2. Evaluation Results Table
| Question | Kind | Level | Score | Raw | Best | Margin | Supp | Cov | Unfound | Correct |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| What was the total revenue for FY 2025-26? | fact | high | 100 | 100 | 5.89 | 3.73 | 5 | 1.00 | 0 | Y |
| What was the net profit after tax? | fact | high | 95 | 95 | 2.21 | 2.20 | 5 | 1.00 | 0 | Y |
| What was the earnings per share? | fact | medium | 69 | 69 | 0.10 | 0.09 | 5 | 1.00 | 0 | Y |
| What was the final dividend recommended? | fact | medium | 68 | 68 | 0.01 | 0.01 | 5 | 1.00 | 0 | Y |
| Who is the statutory auditor? | fact | medium | 68 | 68 | 0.02 | 0.02 | 3 | 1.00 | 0 | Y |
| Who chairs the Audit Committee? | fact | high | 91 | 91 | 1.76 | 1.75 | 4 | 1.00 | 0 | Y |
| What was the employee attrition rate? | fact | medium | 68 | 68 | 0.01 | 0.01 | 3 | 1.00 | 0 | Y |
| What acquisition was approved after year end? | fact | medium | 68 | 68 | 0.02 | 0.02 | 5 | 1.00 | 0 | Y |
| What did the auditors highlight in the Emphasis of Matter? | fact | high | 70 | 70 | 0.14 | 0.13 | 4 | 1.00 | 0 | Y |
| What were the key audit matters? | fact | high | 77 | 77 | 1.04 | 1.03 | 5 | 0.67 | 0 | Y |
| What makes up the INR 22.4 crore contingent liabilities? | fact | high | 82 | 82 | 1.90 | 1.88 | 5 | 0.25 | 0 | Y |
| What were the related party transactions? | fact | high | 92 | 92 | 1.81 | 1.80 | 2 | 1.00 | 0 | Y |
| What were the capital commitments? | fact | medium | 68 | 68 | 0.02 | 0.02 | 3 | 1.00 | 0 | Y |
| What was the customer concentration from top five clients? | fact | high | 79 | 79 | 0.85 | 0.83 | 2 | 1.00 | 0 | Y |
| What was the share of revenue in US dollars? | fact | medium | 68 | 68 | 0.01 | 0.01 | 5 | 1.00 | 0 | Y |
| What was the GST disputed demand? | fact | medium | 68 | 68 | 0.01 | 0.01 | 3 | 1.00 | 0 | Y |
| What were the total assets? | fact | medium | 68 | 68 | 0.01 | 0.01 | 5 | 1.00 | 0 | Y |
| What was the internal audit observation? | fact | medium | 68 | 68 | 0.01 | 0.01 | 3 | 1.00 | 0 | Y |
| How many times did the Audit Committee meet? | fact | high | 95 | 95 | 2.09 | 2.07 | 2 | 1.00 | 0 | Y |
| What is the dividend face value? | fact | medium | 68 | 68 | 0.01 | 0.01 | 3 | 1.00 | 0 | Y |
| What was the EBITDA margin? | derived | low | 39 | 82 | 1.37 | 1.36 | 5 | 1.00 | 1 | - |
| What was the percentage growth in total assets? | derived | low | 39 | 65 | 0.01 | 0.01 | 2 | 1.00 | 1 | - |
| What was the combined total of GST and income tax disputes? | derived | low | 39 | 63 | 0.01 | 0.01 | 3 | 1.00 | 1 | - |
| What was the audit fee paid to statutory auditors? | refusal | no_evidence | - | - | - | - | 0 | - | 0 | Y |
| What are the cybersecurity risks? | refusal | no_evidence | - | - | - | - | 0 | - | 0 | Y |
| What was the CEO salary? | refusal | no_evidence | - | - | - | - | 0 | - | 0 | Y |
| What is the capital of France? | refusal | no_evidence | - | - | - | - | 0 | - | 0 | Y |
| Who are the competitors? | refusal | no_evidence | - | - | - | - | 0 | - | 0 | Y |
| How many employees does the company have? | refusal | no_evidence | - | - | - | - | 0 | - | 0 | Y |

## 3. Confusion Matrix (Fact & Refusal, excluding verified)
| Level | Correct (Y) | Wrong (N) | Total |
| :--- | :---: | :---: | :---: |
| high | 9 | 0 | 9 |
| medium | 11 | 0 | 11 |
| low | 0 | 0 | 0 |
| no_evidence | 6 | 0 | 6 |
| unscored | 0 | 0 | 0 |
| **Total** | **26** | **0** | **26** |

## 4. Key Safety Metrics
- **Wrong answers (correct = N) at level High**: 0
- **Wrong answers (correct = N) at level Medium**: 0
- **Derived questions at level High**: 0 *(must always be 0)*
- **Total Unsafe Answers at High (Wrong + Derived)**: **0**

## 5. Threshold Grid Search & Calibration
Reconstructed confidence levels across candidate settings without new LLM queries:
- **Hard rules applied**: level becomes `low` if ungrounded numbers > 0, citation coverage = 0, or best score < -4.0.
- **High criteria**: `raw_score >= HIGH` and (`supporting passages >= 2` or `margin >= 2.0`).
- **Medium criteria**: `raw_score >= MEDIUM`.

| HIGH | MEDIUM | Wrong@High | Wrong@Med/High | Correct Facts@High | Correct Facts@Med | Correct Facts@Low |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 50 | 20 | 0 | 0 | 20 | 0 | 0 |
| 50 | 25 | 0 | 0 | 20 | 0 | 0 |
| 50 | 30 | 0 | 0 | 20 | 0 | 0 |
| 50 | 35 | 0 | 0 | 20 | 0 | 0 |
| 50 | 40 | 0 | 0 | 20 | 0 | 0 |
| 50 | 45 | 0 | 0 | 20 | 0 | 0 |
| 55 | 20 | 0 | 0 | 20 | 0 | 0 |
| 55 | 25 | 0 | 0 | 20 | 0 | 0 |
| 55 | 30 | 0 | 0 | 20 | 0 | 0 |
| 55 | 35 | 0 | 0 | 20 | 0 | 0 |
| 55 | 40 | 0 | 0 | 20 | 0 | 0 |
| 55 | 45 | 0 | 0 | 20 | 0 | 0 |
| 55 | 50 | 0 | 0 | 20 | 0 | 0 |
| 60 | 20 | 0 | 0 | 20 | 0 | 0 |
| 60 | 25 | 0 | 0 | 20 | 0 | 0 |
| 60 | 30 | 0 | 0 | 20 | 0 | 0 |
| 60 | 35 | 0 | 0 | 20 | 0 | 0 |
| 60 | 40 | 0 | 0 | 20 | 0 | 0 |
| 60 | 45 | 0 | 0 | 20 | 0 | 0 |
| 60 | 50 | 0 | 0 | 20 | 0 | 0 |
| 60 | 55 | 0 | 0 | 20 | 0 | 0 |
| 65 | 20 | 0 | 0 | 20 | 0 | 0 |
| 65 | 25 | 0 | 0 | 20 | 0 | 0 |
| 65 | 30 | 0 | 0 | 20 | 0 | 0 |
| 65 | 35 | 0 | 0 | 20 | 0 | 0 |
| 65 | 40 | 0 | 0 | 20 | 0 | 0 |
| 65 | 45 | 0 | 0 | 20 | 0 | 0 |
| 65 | 50 | 0 | 0 | 20 | 0 | 0 |
| 65 | 55 | 0 | 0 | 20 | 0 | 0 |
| 65 | 60 | 0 | 0 | 20 | 0 | 0 |
| 70 | 20 | 0 | 0 | 9 | 11 | 0 |
| 70 | 25 | 0 | 0 | 9 | 11 | 0 |
| 70 | 30 | 0 | 0 | 9 | 11 | 0 |
| 70 | 35 | 0 | 0 | 9 | 11 | 0 |
| 70 | 40 | 0 | 0 | 9 | 11 | 0 |
| 70 | 45 | 0 | 0 | 9 | 11 | 0 |
| 70 | 50 | 0 | 0 | 9 | 11 | 0 |
| 70 | 55 | 0 | 0 | 9 | 11 | 0 |
| 70 | 60 | 0 | 0 | 9 | 11 | 0 |
| 75 | 20 | 0 | 0 | 8 | 12 | 0 |
| 75 | 25 | 0 | 0 | 8 | 12 | 0 |
| 75 | 30 | 0 | 0 | 8 | 12 | 0 |
| 75 | 35 | 0 | 0 | 8 | 12 | 0 |
| 75 | 40 | 0 | 0 | 8 | 12 | 0 |
| 75 | 45 | 0 | 0 | 8 | 12 | 0 |
| 75 | 50 | 0 | 0 | 8 | 12 | 0 |
| 75 | 55 | 0 | 0 | 8 | 12 | 0 |
| 75 | 60 | 0 | 0 | 8 | 12 | 0 |
| 80 | 20 | 0 | 0 | 6 | 14 | 0 |
| 80 | 25 | 0 | 0 | 6 | 14 | 0 |
| 80 | 30 | 0 | 0 | 6 | 14 | 0 |
| 80 | 35 | 0 | 0 | 6 | 14 | 0 |
| 80 | 40 | 0 | 0 | 6 | 14 | 0 |
| 80 | 45 | 0 | 0 | 6 | 14 | 0 |
| 80 | 50 | 0 | 0 | 6 | 14 | 0 |
| 80 | 55 | 0 | 0 | 6 | 14 | 0 |
| 80 | 60 | 0 | 0 | 6 | 14 | 0 |
| 85 | 20 | 0 | 0 | 5 | 15 | 0 |
| 85 | 25 | 0 | 0 | 5 | 15 | 0 |
| 85 | 30 | 0 | 0 | 5 | 15 | 0 |
| 85 | 35 | 0 | 0 | 5 | 15 | 0 |
| 85 | 40 | 0 | 0 | 5 | 15 | 0 |
| 85 | 45 | 0 | 0 | 5 | 15 | 0 |
| 85 | 50 | 0 | 0 | 5 | 15 | 0 |
| 85 | 55 | 0 | 0 | 5 | 15 | 0 |
| 85 | 60 | 0 | 0 | 5 | 15 | 0 |
| 90 | 20 | 0 | 0 | 5 | 15 | 0 |
| 90 | 25 | 0 | 0 | 5 | 15 | 0 |
| 90 | 30 | 0 | 0 | 5 | 15 | 0 |
| 90 | 35 | 0 | 0 | 5 | 15 | 0 |
| 90 | 40 | 0 | 0 | 5 | 15 | 0 |
| 90 | 45 | 0 | 0 | 5 | 15 | 0 |
| 90 | 50 | 0 | 0 | 5 | 15 | 0 |
| 90 | 55 | 0 | 0 | 5 | 15 | 0 |
| 90 | 60 | 0 | 0 | 5 | 15 | 0 |

### Recommendation Rationale
Setting **`CONF_HIGH_SCORE = 65`** and **`CONF_MEDIUM_SCORE = 60`** maximizes correct fact answers at High (20) with strictly 0 wrong answers at High, minimizing wrong answers across all levels (0 at Med/High).

## 6. False Alarms Review
No false alarms were encountered. All verified correct fact answers attained medium or high confidence.
