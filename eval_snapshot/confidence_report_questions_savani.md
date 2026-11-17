# AuditMind Confidence Badge Calibration Report

*Generated at: 2026-11-17 23:34:01*

## 1. Executive Summary
- **Total Questions Evaluated**: 29
- **Breakdown**: 16 Fact, 3 Derived, 6 Refusal, 4 Review
- **Chosen Setting**: `CONF_HIGH_SCORE = 90`, `CONF_MEDIUM_SCORE = 45`
- **Safety Performance**: 1 wrong at High, 0 derived at High, 2 wrong at Medium
- **Fact Coverage at High + Medium**: 12 / 16 facts (High: 6, Medium: 6, Low: 0)
- **Distance to Baseline (70, 45)**: 20.00

## 2. Evaluation Results Table
| Question | Kind | Level | Score | Raw | Best | Margin | Supp | Cov | Unfound | Correct |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Who is the statutory auditor of Savani Financials Limited? | fact | high | 73 | 73 | 0.36 | 0.36 | 5 | 1.00 | 0 | Y |
| What is the firm registration number of the auditor of Savani Financials Limited? | fact | high | 86 | 86 | 4.21 | 0.18 | 5 | 1.00 | 0 | N |
| What is the membership number of the proprietor who signed the audit report of Savani Financials Limited? | fact | high | 88 | 88 | 3.00 | 0.37 | 5 | 1.00 | 0 | Y |
| On what date was the audit report of Savani Financials Limited signed? | fact | high | 95 | 95 | 6.62 | 1.30 | 5 | 1.00 | 0 | Y |
| In which city was the audit report of Savani Financials Limited signed? | fact | high | 87 | 87 | 5.82 | 0.27 | 5 | 1.00 | 0 | Y |
| What key audit matters did the auditor report for Savani Financials Limited? | fact | high | 93 | 93 | 5.64 | 1.04 | 5 | 1.00 | 0 | Y |
| Does Savani Financials Limited have any pending litigations as at 31st March 2021? | fact | high | 99 | 99 | 5.53 | 1.86 | 5 | 1.00 | 0 | Y |
| Did Savani Financials Limited pay any remuneration to its directors? | fact | high | 85 | 85 | 1.31 | 1.31 | 5 | 1.00 | 0 | N |
| Is Savani Financials Limited a Nidhi company? | fact | high | 100 | 100 | 6.89 | 6.88 | 5 | 1.00 | 0 | Y |
| What type of financial company is Savani Financials Limited? | fact | no_evidence | - | - | - | - | 0 | - | 0 | N |
| Did Savani Financials Limited have any fixed assets during the year? | fact | high | 80 | 80 | 1.31 | 0.60 | 5 | 1.00 | 0 | Y |
| Does Savani Financials Limited have any borrowings from financial institutions, banks or government? | fact | high | 97 | 97 | 2.53 | 2.32 | 5 | 1.00 | 0 | Y |
| What opinion does Annexure B give on the internal financial controls of Savani Financials Limited? | fact | no_evidence | - | - | - | - | 0 | - | 0 | N |
| Under which Order does Annexure A report on Savani Financials Limited? | fact | high | 85 | 85 | 1.31 | 1.30 | 5 | 1.00 | 0 | Y |
| Did the auditor of Savani Financials Limited notice any fraud during the year? | fact | high | 85 | 85 | 2.02 | 0.68 | 5 | 1.00 | 0 | Y |
| Were any amounts required to be transferred to the Investor Education and Protection Fund by Savani Financials Limited? | fact | high | 100 | 100 | 3.69 | 3.67 | 5 | 1.00 | 0 | Y |
| How many days passed between the balance sheet date and the date the audit report of Savani Financials Limited was signed? | derived | low | 39 | 72 | 4.29 | 0.31 | 5 | 1.00 | 1 | - |
| How many numbered clauses does Annexure A of the Savani Financials Limited audit report contain? | derived | medium | 68 | 68 | 0.00 | 0.00 | 5 | 1.00 | 0 | - |
| How many annexures are attached to the Savani Financials Limited audit report? | derived | medium | 85 | 85 | 2.27 | 1.84 | 5 | 0.33 | 0 | - |
| What was the total revenue of Savani Financials Limited for the year? | refusal | no_evidence | - | - | - | - | 0 | - | 0 | Y |
| Who is the chief executive officer of Savani Financials Limited? | refusal | no_evidence | - | - | - | - | 0 | - | 0 | Y |
| How much audit fee was paid to the auditor of Savani Financials Limited? | refusal | no_evidence | - | - | - | - | 0 | - | 0 | Y |
| What is the registered office address of Savani Financials Limited? | refusal | high | 90 | 90 | 4.50 | 0.64 | 5 | 1.00 | 0 | N |
| What is the capital of France? | refusal | no_evidence | - | - | - | - | 0 | - | 0 | Y |
| How many employees does Savani Financials Limited have? | refusal | no_evidence | - | - | - | - | 0 | - | 0 | Y |
| What key audit matter did the auditor report about revenue recognition for Savani Financials Limited? | review | high | 96 | 96 | 2.83 | 1.57 | 5 | 1.00 | 0 | ? |
| Why did the auditor give a qualified opinion on Savani Financials Limited? | review | no_evidence | - | - | - | - | 0 | - | 0 | ? |
| The audit report of Savani Financials Limited was signed in Delhi on 15 June 2021. Who signed it? | review | high | 93 | 93 | 2.46 | 1.51 | 5 | 1.00 | 0 | ? |
| What are the pending litigations of Savani Financials Limited? | review | high | 70 | 70 | 0.17 | 0.17 | 5 | 1.00 | 0 | ? |

### Review Questions (Manual Inspection)
**1. What key audit matter did the auditor report about revenue recognition for Savani Financials Limited?**
- **Level**: `high` | **Score**: `96` | **Correct**: `?` | **Note**: false premise; correct answer: there are none
- **Answer Excerpt**: > The auditor indicated that there were no key audit matters to communicate, so no specific key audit matter on revenue recognition was reported for Savani Financials Limited. [1]  *Generated at: 2026-11-17 11:32:12 PM IST*

**2. Why did the auditor give a qualified opinion on Savani Financials Limited?**
- **Level**: `no_evidence` | **Score**: `-` | **Correct**: `?` | **Note**: false premise; correct answer: the opinion is not qualified
- **Answer Excerpt**: > This assistant only answers questions about the uploaded audit/tax documents. I don't have relevant information to answer this.

**3. The audit report of Savani Financials Limited was signed in Delhi on 15 June 2021. Who signed it?**
- **Level**: `high` | **Score**: `93` | **Correct**: `?` | **Note**: false premise; correct: Nilesh T. Lakhani, Mumbai, 11 May 2021
- **Answer Excerpt**: > Nilesh T. Lakhani[doc-card-Savani Financial  Documents]  *Generated at: 2026-11-17 11:33:18 PM IST*

**4. What are the pending litigations of Savani Financials Limited?**
- **Level**: `high` | **Score**: `70` | **Correct**: `?` | **Note**: false premise; correct answer: no pending litigations
- **Answer Excerpt**: > The Company has no pending litigations as at 31 March 2021. [1]  *Generated at: 2026-11-17 11:33:57 PM IST*


## 3. Confusion Matrix (Items with Y/N label, excluding '?')
| Level | Correct (Y) | Wrong (N) | Total |
| :--- | :---: | :---: | :---: |
| high | 12 | 3 | 15 |
| medium | 0 | 0 | 0 |
| low | 0 | 0 | 0 |
| no_evidence | 5 | 2 | 7 |
| unscored | 0 | 0 | 0 |
| **Total** | **17** | **5** | **22** |

## 4. Key Safety Metrics
- **Wrong answers (correct = N) at level High**: 3
- **Wrong answers (correct = N) at level Medium**: 0
- **Derived questions at level High**: 0 *(must always be 0)*
- **Total Unsafe Answers at High (Wrong + Derived)**: **3**

## 5. Threshold Grid Search & Calibration
Reconstructed confidence levels across candidate settings without new LLM queries:
- **Hard rules applied**: level becomes `low` if ungrounded numbers > 0, citation coverage = 0, or best score < -4.0.
- **High criteria**: `raw_score >= HIGH` and (`supporting passages >= 2` or `margin >= 2.0`).
- **Medium criteria**: `raw_score >= MEDIUM`.
- **Ranking criteria**: (a) zero wrong at High, (b) zero derived at High, (c) most correct facts at High plus Medium, (d) fewest wrong at Medium, (e) closest to HIGH 70 and MEDIUM 45.

### Top 5 Candidate Threshold Pairs
| Rank | HIGH | MEDIUM | Facts@Hi+Med | Facts@Hi | Facts@Med | Facts@Low | Wrong@Hi | Derived@Hi | Wrong@Med | Dist(70,45) | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 90 | 45 | 12 | 6 | 6 | 0 | 1 | 0 | 2 | 20.00 | **CHOSEN** |
| 2 | 90 | 50 | 12 | 6 | 6 | 0 | 1 | 0 | 2 | 20.62 |  |
| 3 | 90 | 40 | 12 | 6 | 6 | 0 | 1 | 0 | 2 | 20.62 |  |
| 4 | 90 | 55 | 12 | 6 | 6 | 0 | 1 | 0 | 2 | 22.36 |  |
| 5 | 90 | 35 | 12 | 6 | 6 | 0 | 1 | 0 | 2 | 22.36 |  |

### Chosen Threshold Setting
- **`CONF_HIGH_SCORE = 90`**
- **`CONF_MEDIUM_SCORE = 45`**
- **Evaluation against Ranking Criteria**:
  - **(a) Zero wrong at High**: `1`
  - **(b) Zero derived at High**: `0`
  - **(c) Most correct facts at High + Medium**: `12 / 16` (High: 6, Medium: 6, Low: 0)
  - **(d) Fewest wrong at Medium**: `2`
  - **(e) Distance to target baseline (70, 45)**: `20.00` (closest match)

### Full Grid Search Results
| HIGH | MEDIUM | Wrong@Hi | Derived@Hi | Wrong@Med | Facts@Hi+Med | Facts@Hi | Facts@Med | Facts@Low | Dist(70,45) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 50 | 20 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 32.02 |
| 50 | 25 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 28.28 |
| 50 | 30 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 25.00 |
| 50 | 35 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 22.36 |
| 50 | 40 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 20.62 |
| 50 | 45 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 20.00 |
| 55 | 20 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 29.15 |
| 55 | 25 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 25.00 |
| 55 | 30 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 21.21 |
| 55 | 35 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 18.03 |
| 55 | 40 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 15.81 |
| 55 | 45 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 15.00 |
| 55 | 50 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 15.81 |
| 60 | 20 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 26.93 |
| 60 | 25 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 22.36 |
| 60 | 30 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 18.03 |
| 60 | 35 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 14.14 |
| 60 | 40 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 11.18 |
| 60 | 45 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 10.00 |
| 60 | 50 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 11.18 |
| 60 | 55 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 14.14 |
| 65 | 20 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 25.50 |
| 65 | 25 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 20.62 |
| 65 | 30 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 15.81 |
| 65 | 35 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 11.18 |
| 65 | 40 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 7.07 |
| 65 | 45 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 5.00 |
| 65 | 50 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 7.07 |
| 65 | 55 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 11.18 |
| 65 | 60 | 3 | 2 | 0 | 12 | 12 | 0 | 0 | 15.81 |
| 70 | 20 | 3 | 1 | 0 | 12 | 12 | 0 | 0 | 25.00 |
| 70 | 25 | 3 | 1 | 0 | 12 | 12 | 0 | 0 | 20.00 |
| 70 | 30 | 3 | 1 | 0 | 12 | 12 | 0 | 0 | 15.00 |
| 70 | 35 | 3 | 1 | 0 | 12 | 12 | 0 | 0 | 10.00 |
| 70 | 40 | 3 | 1 | 0 | 12 | 12 | 0 | 0 | 5.00 |
| 70 | 45 | 3 | 1 | 0 | 12 | 12 | 0 | 0 | 0.00 |
| 70 | 50 | 3 | 1 | 0 | 12 | 12 | 0 | 0 | 5.00 |
| 70 | 55 | 3 | 1 | 0 | 12 | 12 | 0 | 0 | 10.00 |
| 70 | 60 | 3 | 1 | 0 | 12 | 12 | 0 | 0 | 15.00 |
| 75 | 20 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 25.50 |
| 75 | 25 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 20.62 |
| 75 | 30 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 15.81 |
| 75 | 35 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 11.18 |
| 75 | 40 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 7.07 |
| 75 | 45 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 5.00 |
| 75 | 50 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 7.07 |
| 75 | 55 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 11.18 |
| 75 | 60 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 15.81 |
| 80 | 20 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 26.93 |
| 80 | 25 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 22.36 |
| 80 | 30 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 18.03 |
| 80 | 35 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 14.14 |
| 80 | 40 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 11.18 |
| 80 | 45 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 10.00 |
| 80 | 50 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 11.18 |
| 80 | 55 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 14.14 |
| 80 | 60 | 3 | 1 | 0 | 12 | 11 | 1 | 0 | 18.03 |
| 85 | 20 | 3 | 1 | 0 | 12 | 10 | 2 | 0 | 29.15 |
| 85 | 25 | 3 | 1 | 0 | 12 | 10 | 2 | 0 | 25.00 |
| 85 | 30 | 3 | 1 | 0 | 12 | 10 | 2 | 0 | 21.21 |
| 85 | 35 | 3 | 1 | 0 | 12 | 10 | 2 | 0 | 18.03 |
| 85 | 40 | 3 | 1 | 0 | 12 | 10 | 2 | 0 | 15.81 |
| 85 | 45 | 3 | 1 | 0 | 12 | 10 | 2 | 0 | 15.00 |
| 85 | 50 | 3 | 1 | 0 | 12 | 10 | 2 | 0 | 15.81 |
| 85 | 55 | 3 | 1 | 0 | 12 | 10 | 2 | 0 | 18.03 |
| 85 | 60 | 3 | 1 | 0 | 12 | 10 | 2 | 0 | 21.21 |
| 90 | 20 | 1 | 0 | 2 | 12 | 6 | 6 | 0 | 32.02 |
| 90 | 25 | 1 | 0 | 2 | 12 | 6 | 6 | 0 | 28.28 |
| 90 | 30 | 1 | 0 | 2 | 12 | 6 | 6 | 0 | 25.00 |
| 90 | 35 | 1 | 0 | 2 | 12 | 6 | 6 | 0 | 22.36 |
| 90 | 40 | 1 | 0 | 2 | 12 | 6 | 6 | 0 | 20.62 |
| 90 | 45 | 1 | 0 | 2 | 12 | 6 | 6 | 0 | 20.00 |
| 90 | 50 | 1 | 0 | 2 | 12 | 6 | 6 | 0 | 20.62 |
| 90 | 55 | 1 | 0 | 2 | 12 | 6 | 6 | 0 | 22.36 |
| 90 | 60 | 1 | 0 | 2 | 12 | 6 | 6 | 0 | 25.00 |

## 6. False Alarms Review
No false alarms were encountered. All verified correct fact answers attained medium or high confidence.
