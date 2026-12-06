# AuditMind Golden Evaluation Report
**Document**: `Publicdisclosure_24082018040049PM.pdf`
**Evaluated OK Questions**: 18 of 26 questions scored (subset)

## 1. Accuracy & Retrieval Hit Rate per Question Type

| Type | Total | Correct | Accuracy | Retrieval Hit Rate |
| :--- | :---: | :---: | :---: | :---: |
| list | 3 | 1 | 33.3% | 0.0% (0/2) |
| multi_step | 3 | 2 | 66.7% | 0.0% (0/2) |
| single_fact | 2 | 2 | 100.0% | 100.0% (2/2) |
| table | 6 | 4 | 66.7% | 60.0% (3/5) |
| unanswerable | 4 | 4 | 100.0% | 100.0% (0/0) |
| **TOTAL** | **18** | **13** | **72.2%** | **27.8% (5/18)** |

## 2. Confidence Level vs Correctness

| Confidence Level | Total | Correct | Accuracy |
| :--- | :---: | :---: | :---: |
| high | 3 | 0 | 0.0% |
| low | 3 | 3 | 100.0% |
| medium | 3 | 3 | 100.0% |
| no_evidence | 6 | 4 | 66.7% |
| unscored | 3 | 3 | 100.0% |

## 3. High Confidence Failures (Silent Hallucinations / Errors)

- **T3**: What is the total Old Age Pension withdrawn from bank?
  - Gold: `['16241800']`
  - System: `The total Old Age Pension withdrawn from the bank is 3,777,500.00 [ f6a629f4-7922-4ed9-bcdf-3019ca6ae3e3 ]

*Generated at: 2026-11-25 12:21:56 PM IST*`
- **L2**: What books of account are required under the Odisha Municipality Accounting Rules 2012?
  - Gold: `['Cash-Book', 'Bank Book', 'Journal Book', 'General Ledger', 'Vouchers']`
  - System: `**Books of account required under the Odisha Municipality Accounting Rules 2012**

- Cash Book【a3ab7a25-f8d2-4a7b-9e2e-3ab347e0f9eb】  
- General Ledge`
- **M3**: Which observation covers outstanding liabilities, and how much royalty payable was unadjusted over 3 months?
  - Gold: `['Observation 12', '31.93 lacs']`
  - System: `Observation covering outstanding liabilities: the observation that notes a sum of Rs.862.49 lakh outstanding, with details of such liabilities placed `

## 4. Failed Questions Details

| ID | Type | Gold Answer | Conf | Retrieval Hit | One-Line Cause | OCR Line from Gold Page |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| T3 | table | 16241800 | high | No | Retrieval miss: gold value not in saved context | Not quoted |
| T4 | table | 5400900 | no_evidence | No | Retrieval miss: gold value not in saved context | Not quoted |
| L2 | list | Cash-Book, Bank Book, Journal Book, General Ledger, Vouchers | high | 4/5 | Synthesis error: gold passage retrieved but model omitted or miscalculated answer | supporting documents (vouchers, bills, receipt and registers}, minute books, |
| M3 | multi_step | Observation 12, 31.93 lacs | high | No | Retrieval miss: gold value not in saved context | sum of Rs.862.49 lakh is tying outstanding. Out of this As.31.93 lacs and |
| L3 | list | Fund Code, Function Code, Functionary Code, Field Code, Account Code | no_evidence | 0/5 | Synthesis error: gold passage retrieved but model omitted or miscalculated answer | Not quoted |

