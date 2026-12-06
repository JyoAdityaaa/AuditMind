# AuditMind Confidence Badge Calibration Report

*Generated at: 2026-11-18 00:01:37*

## 1. Executive Summary
- **Total Questions Evaluated**: 29
- **Breakdown**: 20 Fact, 3 Derived, 6 Refusal
- **Chosen Setting**: `CONF_HIGH_SCORE = 70`, `CONF_MEDIUM_SCORE = 45`
- **Safety Performance**: 0 wrong at High, 0 derived at High, 0 wrong at Medium
- **Fact Coverage at High + Medium**: 20 / 20 facts (High: 9, Medium: 11, Low: 0)
- **Distance to Baseline (70, 45)**: 0.00

## 2. Evaluation Results Table
| Question | Kind | Level | Score | Raw | Best | Margin | Supp | Cov | Unfound | Correct |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| What was the total revenue for FY 2025-26? | fact | high | 100 | 100 | 5.89 | 3.73 | 5 | 1.00 | 0 | Y |
| What was the net profit after tax? | fact | high | 95 | 95 | 2.21 | 2.20 | 5 | 1.00 | 0 | Y |
| What was the earnings per share? | fact | medium | 69 | 69 | 0.10 | 0.09 | 5 | 1.00 | 0 | Y |
| What was the final dividend recommended? | fact | medium | 68 | 68 | 0.01 | 0.01 | 5 | 1.00 | 0 | Y |
| Who is the statutory auditor? | fact | medium | 68 | 68 | 0.02 | 0.02 | 3 | 1.00 | 0 | Y |
| Who chairs the Audit Committee? | fact | high | 84 | 84 | 1.76 | 1.75 | 4 | 0.50 | 0 | Y |
| What was the employee attrition rate? | fact | medium | 68 | 68 | 0.01 | 0.01 | 3 | 1.00 | 0 | Y |
| What acquisition was approved after year end? | fact | medium | 68 | 68 | 0.02 | 0.02 | 5 | 1.00 | 0 | Y |
| What did the auditors highlight in the Emphasis of Matter? | fact | high | 70 | 70 | 0.14 | 0.13 | 4 | 1.00 | 0 | Y |
| What were the key audit matters? | fact | high | 82 | 82 | 1.04 | 1.03 | 5 | 1.00 | 0 | Y |
| What makes up the INR 22.4 crore contingent liabilities? | fact | high | 89 | 89 | 1.90 | 1.88 | 5 | 0.75 | 0 | Y |
| What were the related party transactions? | fact | high | 84 | 84 | 1.81 | 1.80 | 2 | 0.50 | 0 | Y |
| What were the capital commitments? | fact | medium | 68 | 68 | 0.02 | 0.02 | 3 | 1.00 | 0 | Y |
| What was the customer concentration from top five clients? | fact | high | 79 | 79 | 0.85 | 0.83 | 2 | 1.00 | 0 | Y |
| What was the share of revenue in US dollars? | fact | medium | 68 | 68 | 0.01 | 0.01 | 5 | 1.00 | 0 | Y |
| What was the GST disputed demand? | fact | medium | 68 | 68 | 0.01 | 0.01 | 3 | 1.00 | 0 | Y |
| What were the total assets? | fact | medium | 68 | 68 | 0.01 | 0.01 | 5 | 1.00 | 0 | Y |
| What was the internal audit observation? | fact | medium | 61 | 61 | 0.01 | 0.01 | 3 | 0.50 | 0 | Y |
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
| How many employees does the company have? | refusal | low | 39 | 53 | 0.00 | 0.00 | 5 | 0.00 | 0 | N |

## 3. Confusion Matrix (Items with Y/N label, excluding '?')
| Level | Correct (Y) | Wrong (N) | Total |
| :--- | :---: | :---: | :---: |
| high | 9 | 0 | 9 |
| medium | 11 | 0 | 11 |
| low | 0 | 1 | 1 |
| no_evidence | 5 | 0 | 5 |
| unscored | 0 | 0 | 0 |
| **Total** | **25** | **1** | **26** |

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
- **Ranking criteria**: (a) zero wrong at High, (b) zero derived at High, (c) most correct facts at High plus Medium, (d) fewest wrong at Medium, (e) closest to HIGH 70 and MEDIUM 45.

### Top 5 Candidate Threshold Pairs
| Rank | HIGH | MEDIUM | Facts@Hi+Med | Facts@Hi | Facts@Med | Facts@Low | Wrong@Hi | Derived@Hi | Wrong@Med | Dist(70,45) | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 70 | 45 | 20 | 9 | 11 | 0 | 0 | 0 | 0 | 0.00 | **CHOSEN** |
| 2 | 75 | 45 | 20 | 8 | 12 | 0 | 0 | 0 | 0 | 5.00 |  |
| 3 | 70 | 50 | 20 | 9 | 11 | 0 | 0 | 0 | 0 | 5.00 |  |
| 4 | 70 | 40 | 20 | 9 | 11 | 0 | 0 | 0 | 0 | 5.00 |  |
| 5 | 65 | 45 | 20 | 19 | 1 | 0 | 0 | 0 | 0 | 5.00 |  |

### Chosen Threshold Setting
- **`CONF_HIGH_SCORE = 70`**
- **`CONF_MEDIUM_SCORE = 45`**
- **Evaluation against Ranking Criteria**:
  - **(a) Zero wrong at High**: `0`
  - **(b) Zero derived at High**: `0`
  - **(c) Most correct facts at High + Medium**: `20 / 20` (High: 9, Medium: 11, Low: 0)
  - **(d) Fewest wrong at Medium**: `0`
  - **(e) Distance to target baseline (70, 45)**: `0.00` (closest match)

### Full Grid Search Results
| HIGH | MEDIUM | Wrong@Hi | Derived@Hi | Wrong@Med | Facts@Hi+Med | Facts@Hi | Facts@Med | Facts@Low | Dist(70,45) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 50 | 20 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 32.02 |
| 50 | 25 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 28.28 |
| 50 | 30 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 25.00 |
| 50 | 35 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 22.36 |
| 50 | 40 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 20.62 |
| 50 | 45 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 20.00 |
| 55 | 20 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 29.15 |
| 55 | 25 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 25.00 |
| 55 | 30 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 21.21 |
| 55 | 35 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 18.03 |
| 55 | 40 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 15.81 |
| 55 | 45 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 15.00 |
| 55 | 50 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 15.81 |
| 60 | 20 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 26.93 |
| 60 | 25 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 22.36 |
| 60 | 30 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 18.03 |
| 60 | 35 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 14.14 |
| 60 | 40 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 11.18 |
| 60 | 45 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 10.00 |
| 60 | 50 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 11.18 |
| 60 | 55 | 0 | 0 | 0 | 20 | 20 | 0 | 0 | 14.14 |
| 65 | 20 | 0 | 0 | 0 | 20 | 19 | 1 | 0 | 25.50 |
| 65 | 25 | 0 | 0 | 0 | 20 | 19 | 1 | 0 | 20.62 |
| 65 | 30 | 0 | 0 | 0 | 20 | 19 | 1 | 0 | 15.81 |
| 65 | 35 | 0 | 0 | 0 | 20 | 19 | 1 | 0 | 11.18 |
| 65 | 40 | 0 | 0 | 0 | 20 | 19 | 1 | 0 | 7.07 |
| 65 | 45 | 0 | 0 | 0 | 20 | 19 | 1 | 0 | 5.00 |
| 65 | 50 | 0 | 0 | 0 | 20 | 19 | 1 | 0 | 7.07 |
| 65 | 55 | 0 | 0 | 0 | 20 | 19 | 1 | 0 | 11.18 |
| 65 | 60 | 0 | 0 | 0 | 20 | 19 | 1 | 0 | 15.81 |
| 70 | 20 | 0 | 0 | 0 | 20 | 9 | 11 | 0 | 25.00 |
| 70 | 25 | 0 | 0 | 0 | 20 | 9 | 11 | 0 | 20.00 |
| 70 | 30 | 0 | 0 | 0 | 20 | 9 | 11 | 0 | 15.00 |
| 70 | 35 | 0 | 0 | 0 | 20 | 9 | 11 | 0 | 10.00 |
| 70 | 40 | 0 | 0 | 0 | 20 | 9 | 11 | 0 | 5.00 |
| 70 | 45 | 0 | 0 | 0 | 20 | 9 | 11 | 0 | 0.00 |
| 70 | 50 | 0 | 0 | 0 | 20 | 9 | 11 | 0 | 5.00 |
| 70 | 55 | 0 | 0 | 0 | 20 | 9 | 11 | 0 | 10.00 |
| 70 | 60 | 0 | 0 | 0 | 20 | 9 | 11 | 0 | 15.00 |
| 75 | 20 | 0 | 0 | 0 | 20 | 8 | 12 | 0 | 25.50 |
| 75 | 25 | 0 | 0 | 0 | 20 | 8 | 12 | 0 | 20.62 |
| 75 | 30 | 0 | 0 | 0 | 20 | 8 | 12 | 0 | 15.81 |
| 75 | 35 | 0 | 0 | 0 | 20 | 8 | 12 | 0 | 11.18 |
| 75 | 40 | 0 | 0 | 0 | 20 | 8 | 12 | 0 | 7.07 |
| 75 | 45 | 0 | 0 | 0 | 20 | 8 | 12 | 0 | 5.00 |
| 75 | 50 | 0 | 0 | 0 | 20 | 8 | 12 | 0 | 7.07 |
| 75 | 55 | 0 | 0 | 0 | 20 | 8 | 12 | 0 | 11.18 |
| 75 | 60 | 0 | 0 | 0 | 20 | 8 | 12 | 0 | 15.81 |
| 80 | 20 | 0 | 0 | 0 | 20 | 7 | 13 | 0 | 26.93 |
| 80 | 25 | 0 | 0 | 0 | 20 | 7 | 13 | 0 | 22.36 |
| 80 | 30 | 0 | 0 | 0 | 20 | 7 | 13 | 0 | 18.03 |
| 80 | 35 | 0 | 0 | 0 | 20 | 7 | 13 | 0 | 14.14 |
| 80 | 40 | 0 | 0 | 0 | 20 | 7 | 13 | 0 | 11.18 |
| 80 | 45 | 0 | 0 | 0 | 20 | 7 | 13 | 0 | 10.00 |
| 80 | 50 | 0 | 0 | 0 | 20 | 7 | 13 | 0 | 11.18 |
| 80 | 55 | 0 | 0 | 0 | 20 | 7 | 13 | 0 | 14.14 |
| 80 | 60 | 0 | 0 | 0 | 20 | 7 | 13 | 0 | 18.03 |
| 85 | 20 | 0 | 0 | 0 | 20 | 4 | 16 | 0 | 29.15 |
| 85 | 25 | 0 | 0 | 0 | 20 | 4 | 16 | 0 | 25.00 |
| 85 | 30 | 0 | 0 | 0 | 20 | 4 | 16 | 0 | 21.21 |
| 85 | 35 | 0 | 0 | 0 | 20 | 4 | 16 | 0 | 18.03 |
| 85 | 40 | 0 | 0 | 0 | 20 | 4 | 16 | 0 | 15.81 |
| 85 | 45 | 0 | 0 | 0 | 20 | 4 | 16 | 0 | 15.00 |
| 85 | 50 | 0 | 0 | 0 | 20 | 4 | 16 | 0 | 15.81 |
| 85 | 55 | 0 | 0 | 0 | 20 | 4 | 16 | 0 | 18.03 |
| 85 | 60 | 0 | 0 | 0 | 20 | 4 | 16 | 0 | 21.21 |
| 90 | 20 | 0 | 0 | 0 | 20 | 3 | 17 | 0 | 32.02 |
| 90 | 25 | 0 | 0 | 0 | 20 | 3 | 17 | 0 | 28.28 |
| 90 | 30 | 0 | 0 | 0 | 20 | 3 | 17 | 0 | 25.00 |
| 90 | 35 | 0 | 0 | 0 | 20 | 3 | 17 | 0 | 22.36 |
| 90 | 40 | 0 | 0 | 0 | 20 | 3 | 17 | 0 | 20.62 |
| 90 | 45 | 0 | 0 | 0 | 20 | 3 | 17 | 0 | 20.00 |
| 90 | 50 | 0 | 0 | 0 | 20 | 3 | 17 | 0 | 20.62 |
| 90 | 55 | 0 | 0 | 0 | 20 | 3 | 17 | 0 | 22.36 |
| 90 | 60 | 0 | 0 | 0 | 20 | 3 | 17 | 0 | 25.00 |

## 6. False Alarms Review
No false alarms were encountered. All verified correct fact answers attained medium or high confidence.

