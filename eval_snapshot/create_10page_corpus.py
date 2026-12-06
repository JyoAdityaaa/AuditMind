#!/usr/bin/env python3
"""
eval_snapshot/create_10page_corpus.py — Generates a 10-page enterprise financial audit corpus.
Contains > 300 numeric tokens, Indian digit grouping, bracketed negatives, decimals,
percentages, dates, shaded header rows, two-column layouts, footnotes, and identifiers.
"""

import os
import fitz

def generate_10page_pdf(output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc = fitz.open()

    # Common dimensions: A4 (595.3 x 841.9 pt)
    w, h = 595.3, 841.9

    def draw_header_footer(page, title, p_num):
        # Header line & title
        page.draw_line(fitz.Point(50, 40), fitz.Point(545, 40), color=(0.2, 0.3, 0.4), width=1.0)
        page.insert_text(fitz.Point(50, 35), "TestCorp Technologies Limited — Annual Report FY 2025-26", fontsize=8.5, fontname="helv", color=(0.2, 0.3, 0.4))
        page.insert_text(fitz.Point(450, 35), "CIN: L72200TG2015PLC098765", fontsize=8.0, fontname="helv", color=(0.4, 0.4, 0.4))
        # Footer
        page.draw_line(fitz.Point(50, 805), fitz.Point(545, 805), color=(0.7, 0.7, 0.7), width=0.5)
        page.insert_text(fitz.Point(50, 818), "Confidential — For Audit & Regulatory Inspection Only", fontsize=8.0, fontname="helv", color=(0.5, 0.5, 0.5))
        page.insert_text(fitz.Point(510, 818), f"Page {p_num}", fontsize=8.5, fontname="helv", color=(0.2, 0.3, 0.4))

    def draw_table(page, start_y, headers, rows, col_widths, row_height=20):
        total_w = sum(col_widths)
        x0 = 50.0
        # Draw header row background
        header_rect = fitz.Rect(x0, start_y, x0 + total_w, start_y + row_height)
        page.draw_rect(header_rect, fill=(0.17, 0.24, 0.31), color=None)
        # Header text
        curr_x = x0
        for i, h_text in enumerate(headers):
            page.insert_text(fitz.Point(curr_x + 5, start_y + 14), h_text, fontsize=9.0, fontname="hebo", color=(1.0, 1.0, 1.0))
            curr_x += col_widths[i]

        curr_y = start_y + row_height
        for r_idx, row in enumerate(rows):
            row_rect = fitz.Rect(x0, curr_y, x0 + total_w, curr_y + row_height)
            if r_idx % 2 == 1:
                page.draw_rect(row_rect, fill=(0.95, 0.95, 0.95), color=None)
            page.draw_line(fitz.Point(x0, curr_y + row_height), fitz.Point(x0 + total_w, curr_y + row_height), color=(0.8, 0.8, 0.8), width=0.5)

            curr_x = x0
            for i, cell_val in enumerate(row):
                # Right align numbers if column > 0
                font = "helv"
                if i == 0 and ("Total" in cell_val or "Profit" in cell_val or "Net" in cell_val):
                    font = "hebo"
                page.insert_text(fitz.Point(curr_x + 5, curr_y + 14), str(cell_val), fontsize=8.5, fontname=font, color=(0.1, 0.1, 0.1))
                curr_x += col_widths[i]
            curr_y += row_height

        # Outline box
        page.draw_rect(fitz.Rect(x0, start_y, x0 + total_w, curr_y), color=(0.5, 0.5, 0.5), width=0.75)
        return curr_y

    # =========================================================================
    # PAGE 1: Financial Highlights & KPI Dashboard
    # =========================================================================
    p1 = doc.new_page(width=w, height=h)
    draw_header_footer(p1, "Financial Highlights", 1)
    p1.insert_text(fitz.Point(50, 70), "1. Executive Financial Summary FY 2025-26", fontsize=14, fontname="hebo", color=(0.1, 0.2, 0.3))
    p1.insert_textbox(
        fitz.Rect(50, 85, 545, 140),
        "TestCorp Technologies Limited reported robust financial performance for the financial year ended 31st March 2026. "
        "Total revenue grew by 18.5% over the previous year. Operating profit margin improved to 21.25%, driven by efficiency gains. "
        "The Board recommended a final dividend of INR 3.50 per equity share of face value INR 2.00 each, pending shareholder approval at the AGM on 15/07/2026.",
        fontsize=9.5, fontname="helv"
    )
    p1_headers = ["Particulars", "FY 2025-26 (INR)", "FY 2024-25 (INR)", "Growth (%)"]
    p1_rows = [
        ["Revenue from Operations", "84,52,190.00", "71,32,650.00", "18.50%"],
        ["Other Income", "3,45,610.50", "2,98,400.00", "15.82%"],
        ["Total Revenue", "87,97,800.50", "74,31,050.00", "18.39%"],
        ["Operating Expenses", "(54,32,400.00)", "(46,20,500.00)", "17.57%"],
        ["EBITDA", "33,65,400.50", "28,10,550.00", "19.74%"],
        ["Depreciation & Amortization", "(4,20,150.00)", "(3,80,200.00)", "10.51%"],
        ["Finance Costs", "(1,15,400.00)", "(1,35,600.00)", "(14.90%)"],
        ["Profit Before Tax (PBT)", "28,29,850.50", "22,94,750.00", "23.32%"],
        ["Tax Expense", "(7,07,462.63)", "(5,73,687.50)", "23.32%"],
        ["Net Profit After Tax (PAT)", "21,22,387.87", "17,21,062.50", "23.32%"],
        ["Basic EPS (INR)", "15.42", "12.50", "23.36%"],
        ["Diluted EPS (INR)", "15.38", "12.45", "23.53%"],
    ]
    draw_table(p1, 150, p1_headers, p1_rows, [180, 115, 115, 85])

    # =========================================================================
    # PAGE 2: Balance Sheet — Assets
    # =========================================================================
    p2 = doc.new_page(width=w, height=h)
    draw_header_footer(p2, "Balance Sheet Assets", 2)
    p2.insert_text(fitz.Point(50, 70), "2. Standalone Balance Sheet — Non-Current & Current Assets", fontsize=14, fontname="hebo", color=(0.1, 0.2, 0.3))
    p2.insert_text(fitz.Point(50, 88), "All amounts stated in Indian Rupees (INR) as at 31st March 2026 and 31st March 2025.", fontsize=9, fontname="helv")
    p2_headers = ["Asset Category", "Note", "As at 31/03/2026", "As at 31/03/2025"]
    p2_rows = [
        ["Property, Plant and Equipment", "3", "1,45,67,890.00", "1,32,45,600.00"],
        ["Capital Work-in-Progress", "3", "12,34,567.89", "8,50,000.00"],
        ["Right-of-Use Assets", "4", "23,45,678.00", "26,80,000.00"],
        ["Intangible Assets", "5", "8,90,123.00", "6,50,000.00"],
        ["Financial Investments (Non-Current)", "6", "34,56,789.00", "30,00,000.00"],
        ["Deferred Tax Assets (Net)", "7", "5,67,890.00", "4,20,000.00"],
        ["Long-Term Loans & Advances", "8", "14,20,500.00", "11,50,000.00"],
        ["Other Non-Current Assets", "9", "6,75,400.00", "5,10,000.00"],
        ["Total Non-Current Assets", "Sub", "2,51,58,837.89", "2,25,05,600.00"],
        ["Inventories", "10", "56,78,901.00", "48,20,000.00"],
        ["Trade Receivables", "11", "67,89,012.00", "59,40,000.00"],
        ["Cash and Cash Equivalents", "12", "89,01,234.00", "87,13,231.60"],
        ["Bank Balances Other than Cash", "12", "23,45,670.00", "15,00,000.00"],
        ["Other Current Assets", "13", "7,89,012.00", "6,20,000.00"],
        ["Total Current Assets", "Sub", "2,45,03,829.00", "2,15,93,231.60"],
        ["Total Assets", "Total", "4,96,62,666.89", "4,40,98,831.60"],
    ]
    draw_table(p2, 110, p2_headers, p2_rows, [220, 50, 115, 110])

    # =========================================================================
    # PAGE 3: Balance Sheet — Equity & Liabilities
    # =========================================================================
    p3 = doc.new_page(width=w, height=h)
    draw_header_footer(p3, "Balance Sheet Equity & Liabilities", 3)
    p3.insert_text(fitz.Point(50, 70), "3. Standalone Balance Sheet — Equity and Liabilities", fontsize=14, fontname="hebo", color=(0.1, 0.2, 0.3))
    p3.insert_text(fitz.Point(50, 88), "As at 31st March 2026 (INR in Full Numbers, with Indian Grouping)", fontsize=9, fontname="helv")
    p3_headers = ["Equity & Liabilities", "Note", "As at 31/03/2026", "As at 31/03/2025"]
    p3_rows = [
        ["Equity Share Capital (Face Value INR 2)", "14", "50,00,000.00", "50,00,000.00"],
        ["Other Equity & Retained Earnings", "15", "2,48,39,788.00", "2,30,67,400.00"],
        ["Total Shareholders' Funds", "Sub", "2,98,39,788.00", "2,80,67,400.00"],
        ["Long-Term Borrowings", "16", "65,43,210.00", "72,00,000.00"],
        ["Lease Liabilities (Non-Current)", "17", "18,90,123.00", "22,50,000.00"],
        ["Long-Term Provisions", "18", "8,76,543.00", "7,80,000.00"],
        ["Deferred Tax Liabilities", "19", "4,32,109.00", "3,90,000.00"],
        ["Total Non-Current Liabilities", "Sub", "97,41,985.00", "1,06,20,000.00"],
        ["Short-Term Borrowings", "20", "32,10,987.00", "18,40,000.00"],
        ["Trade Payables to MSME", "21", "8,45,230.00", "6,50,000.00"],
        ["Trade Payables to Others", "21", "34,75,868.00", "18,50,000.00"],
        ["Other Current Financial Liabilities", "22", "12,34,567.00", "5,40,000.00"],
        ["Short-Term Provisions", "23", "6,54,321.00", "2,80,000.00"],
        ["Current Tax Liabilities (Net)", "24", "6,59,920.89", "2,51,431.60"],
        ["Total Current Liabilities", "Sub", "1,00,80,893.89", "54,11,431.60"],
        ["Total Equity and Liabilities", "Total", "4,96,62,666.89", "4,40,98,831.60"],
    ]
    draw_table(p3, 110, p3_headers, p3_rows, [220, 50, 115, 110])

    # =========================================================================
    # PAGE 4: Statement of Profit and Loss
    # =========================================================================
    p4 = doc.new_page(width=w, height=h)
    draw_header_footer(p4, "Profit and Loss Statement", 4)
    p4.insert_text(fitz.Point(50, 70), "4. Statement of Profit and Loss for Year Ended 31/03/2026", fontsize=14, fontname="hebo", color=(0.1, 0.2, 0.3))
    p4_headers = ["Income & Expense Item", "Schedule", "Year 2025-26 (INR)", "Year 2024-25 (INR)"]
    p4_rows = [
        ["Sale of Products", "25", "1,25,45,670.00", "1,05,20,000.00"],
        ["Sale of Software Services", "25", "85,20,150.00", "72,15,000.00"],
        ["Gross Revenue from Operations", "Sub", "2,10,65,820.00", "1,77,35,000.00"],
        ["Less: GST Collected & Remitted", "25", "(37,91,847.60)", "(31,92,300.00)"],
        ["Net Revenue from Operations", "Net", "1,72,73,972.40", "1,45,42,700.00"],
        ["Other Operating Income", "26", "2,45,670.00", "1,80,000.00"],
        ["Total Income", "Total", "1,75,19,642.40", "1,47,22,700.00"],
        ["Cost of Materials Consumed", "27", "(54,32,100.00)", "(45,10,000.00)"],
        ["Purchase of Stock-in-Trade", "27", "(21,45,600.00)", "(18,20,000.00)"],
        ["Changes in Inventories", "28", "3,45,200.00", "1,25,000.00"],
        ["Employee Benefits Expense", "29", "(38,90,450.00)", "(33,50,000.00)"],
        ["Finance Costs", "30", "(1,15,400.00)", "(1,35,600.00)"],
        ["Depreciation Expense", "31", "(4,20,150.00)", "(3,80,200.00)"],
        ["Other Operating Expenses", "32", "(19,85,600.00)", "(16,50,000.00)"],
        ["Total Expenses", "Sub", "(1,36,44,100.00)", "(1,17,20,800.00)"],
        ["Profit Before Tax (PBT)", "PBT", "38,75,542.40", "30,01,900.00"],
        ["Current Tax", "33", "(9,68,885.60)", "(7,50,475.00)"],
        ["Deferred Tax Credit / (Charge)", "33", "(1,45,200.00)", "(98,500.00)"],
        ["Profit for the Year (PAT)", "PAT", "27,61,456.80", "21,52,925.00"],
    ]
    draw_table(p4, 110, p4_headers, p4_rows, [210, 60, 115, 110])

    # =========================================================================
    # PAGE 5: Cash Flow Statement
    # =========================================================================
    p5 = doc.new_page(width=w, height=h)
    draw_header_footer(p5, "Cash Flow Statement", 5)
    p5.insert_text(fitz.Point(50, 70), "5. Cash Flow Statement for Year Ended 31st March 2026", fontsize=14, fontname="hebo", color=(0.1, 0.2, 0.3))
    p5_headers = ["Cash Flow Activity", "Ref", "FY 2025-26 (INR)", "FY 2024-25 (INR)"]
    p5_rows = [
        ["Profit Before Tax as per P&L", "CF1", "38,75,542.40", "30,01,900.00"],
        ["Add: Depreciation & Amortization", "CF1", "4,20,150.00", "3,80,200.00"],
        ["Add: Finance Costs Recognized", "CF1", "1,15,400.00", "1,35,600.00"],
        ["Less: Interest Income", "CF1", "(2,40,000.00)", "(1,90,000.00)"],
        ["Operating Profit before Working Capital", "Sub", "41,71,092.40", "33,27,700.00"],
        ["Increase / (Decrease) in Payables", "WC", "18,21,098.00", "(4,20,000.00)"],
        ["(Increase) / Decrease in Receivables", "WC", "(8,49,012.00)", "(12,50,000.00)"],
        ["(Increase) / Decrease in Inventory", "WC", "(8,58,901.00)", "(6,80,000.00)"],
        ["Cash Generated from Operations", "Ops", "42,84,277.40", "9,77,700.00"],
        ["Income Taxes Paid (Net)", "Tax", "(9,68,885.60)", "(7,50,475.00)"],
        ["Net Cash Flow from Operating Activities (A)", "A", "33,15,391.80", "2,27,225.00"],
        ["Purchase of Fixed Assets & CWIP", "B", "(24,50,000.00)", "(18,00,000.00)"],
        ["Sale of Investments", "B", "6,75,000.00", "4,50,000.00"],
        ["Interest Received", "B", "2,40,000.00", "1,90,000.00"],
        ["Net Cash Flow from Investing Activities (B)", "B", "(15,35,000.00)", "(11,60,000.00)"],
        ["Repayment of Long-Term Borrowings", "C", "(6,56,790.00)", "(5,00,000.00)"],
        ["Finance Costs Paid", "C", "(1,15,400.00)", "(1,35,600.00)"],
        ["Dividends Paid on Equity Shares", "C", "(8,20,200.00)", "(7,00,000.00)"],
        ["Net Cash Flow from Financing Activities (C)", "C", "(15,92,390.00)", "(13,35,600.00)"],
        ["Net Increase in Cash & Cash Equivalents", "A+B+C", "1,88,001.80", "(22,68,375.00)"],
        ["Closing Cash and Bank Balances", "End", "89,01,234.00", "87,13,232.20"],
    ]
    draw_table(p5, 105, p5_headers, p5_rows, [220, 45, 115, 115], row_height=18)

    # =========================================================================
    # PAGE 6: Two-Column Layout Page (Auditor Opinion & Basis)
    # =========================================================================
    p6 = doc.new_page(width=w, height=h)
    draw_header_footer(p6, "Independent Auditor's Opinion", 6)
    p6.insert_text(fitz.Point(50, 70), "6. Independent Auditor's Report — Columnar Presentation", fontsize=14, fontname="hebo", color=(0.1, 0.2, 0.3))
    # Draw two columns
    col1_rect = fitz.Rect(50, 95, 290, 780)
    col2_rect = fitz.Rect(305, 95, 545, 780)
    p6.draw_rect(col1_rect, color=(0.8, 0.8, 0.8), width=0.5)
    p6.draw_rect(col2_rect, color=(0.8, 0.8, 0.8), width=0.5)

    col1_text = (
        "INDEPENDENT AUDITOR'S OPINION\n\n"
        "To the Members of TestCorp Technologies Limited\n\n"
        "Report on the Standalone Financial Statements\n\n"
        "1. Opinion\n"
        "We have audited the standalone financial statements of TestCorp Technologies Limited ('the Company'), which comprise the Balance Sheet as at 31st March 2026, the Statement of Profit and Loss, and the Statement of Cash Flows for the year then ended.\n\n"
        "In our opinion and to the best of our information and according to the explanations given to us, the aforesaid standalone financial statements give the information required by the Companies Act, 2013 in the manner so required and give a true and fair view in conformity with the Indian Accounting Standards (Ind AS) prescribed under section 133 of the Act:\n\n"
        "(a) In the case of the Balance Sheet, of the state of affairs of the Company as at 31st March 2026;\n\n"
        "(b) In the case of the Statement of Profit and Loss, of the net profit of INR 27,61,456.80 for the year ended on that date; and\n\n"
        "(c) In the case of the Cash Flow Statement, of the net cash inflows of INR 1,88,001.80 for the year ended on that date.\n\n"
        "2. Basis for Opinion\n"
        "We conducted our audit in accordance with the Standards on Auditing (SAs) specified under section 143(10) of the Act. Our responsibilities under those standards are further described in the Auditor's Responsibilities section of our report. We are independent of the Company in accordance with the Code of Ethics issued by the Institute of Chartered Accountants of India (ICAI)."
    )
    p6.insert_textbox(fitz.Rect(col1_rect.x0 + 8, col1_rect.y0 + 8, col1_rect.x1 - 8, col1_rect.y1 - 8), col1_text, fontsize=8.5, fontname="helv")

    col2_text = (
        "KEY AUDIT MATTERS\n\n"
        "Key Audit Matters (KAM) are those matters that, in our professional judgment, were of most significance in our audit of the standalone financial statements of the current period:\n\n"
        "1. Revenue Recognition (Ind AS 115)\n"
        "The Company reported revenue from fixed-price contracts of INR 85,20,150.00. Revenue is recognized over time based on the input method (percentage of completion). Estimating the remaining costs to complete involves significant management judgment. Our audit procedures included testing controls over project cost estimation and testing sample contracts.\n\n"
        "2. Valuation of Trade Receivables\n"
        "Trade receivables stood at INR 67,89,012.00 as at 31st March 2026, representing 13.67% of total assets. The provision for expected credit loss (ECL) of INR 1,45,963.76 was assessed based on historical loss experience and aging analysis. We evaluated the ECL model parameters and verified subsequent recoveries.\n\n"
        "3. Capitalized Development Expenditure\n"
        "During the year, the Company capitalized INR 12,34,567.89 under Intangible Assets under Development for its proprietary enterprise AI engine. We assessed technical feasibility under Ind AS 38."
    )
    p6.insert_textbox(fitz.Rect(col2_rect.x0 + 8, col2_rect.y0 + 8, col2_rect.x1 - 8, col2_rect.y1 - 8), col2_text, fontsize=8.5, fontname="helv")

    # =========================================================================
    # PAGE 7: Tax Demands, Litigation & Statutory Registrations
    # =========================================================================
    p7 = doc.new_page(width=w, height=h)
    draw_header_footer(p7, "Taxation & Regulatory Disclosures", 7)
    p7.insert_text(fitz.Point(50, 70), "7. Contingent Liabilities, Pending Litigations & Identifiers", fontsize=14, fontname="hebo", color=(0.1, 0.2, 0.3))
    p7.insert_textbox(
        fitz.Rect(50, 85, 545, 135),
        "Corporate Identification Number (CIN): L72200TG2015PLC098765 | Permanent Account Number (PAN): AAACT1234F\n"
        "Goods and Services Tax Identification Number (GSTIN): 36AAACT1234F1Z8 | Registration Authority: ROC Hyderabad\n"
        "The Company has ongoing tax disputes currently pending before appellate forums as detailed in the litigation summary below:",
        fontsize=9, fontname="helv"
    )
    p7_headers = ["Forum / Authority", "Dispute Nature", "Disputed Amount (INR)", "Pre-deposit (INR)", "Status / Date"]
    p7_rows = [
        ["High Court of Telangana", "GST ITC Reversal", "18,60,000.00", "1,86,000.00", "Pending 15/04/2026"],
        ["Appellate Tribunal (CESTAT)", "Service Tax Audit", "4,50,000.00", "45,000.00", "Pending 20/05/2026"],
        ["CIT (Appeals), Hyderabad", "Income Tax AY 2022-23", "2,80,000.00", "56,000.00", "Hearing 12/01/2026"],
        ["CIT (Appeals), Hyderabad", "Income Tax AY 2023-24", "1,45,000.00", "29,000.00", "Hearing 28/02/2026"],
        ["Commercial Court, Bengaluru", "Vendor Contract Dispute", "7,50,000.00", "1,50,000.00", "Trial 10/06/2026"],
        ["State Pollution Board", "Environmental Compliance", "1,20,000.00", "24,000.00", "Replied 18/03/2026"],
        ["National Stock Exchange", "Listing Regulation 33", "50,000.00", "50,000.00", "Resolved 05/01/2026"],
        ["Bank Guarantees Outstanding", "Performance Bonds", "10,00,000.00", "0.00", "Valid 31/12/2026"],
        ["Capital Commitments", "Civil Works Development", "62,00,000.00", "12,40,000.00", "Executed 30/09/2026"],
        ["Total Contingent Liabilities", "Consolidated", "1,08,55,000.00", "17,80,000.00", "As of 31/03/2026"],
    ]
    draw_table(p7, 145, p7_headers, p7_rows, [145, 115, 95, 80, 60])

    # =========================================================================
    # PAGE 8: Annexure on Internal Financial Controls (CARO & IFC)
    # =========================================================================
    p8 = doc.new_page(width=w, height=h)
    draw_header_footer(p8, "Internal Financial Controls", 8)
    p8.insert_text(fitz.Point(50, 70), "8. Report on Internal Financial Controls under Section 143(3)(i)", fontsize=14, fontname="hebo", color=(0.1, 0.2, 0.3))
    p8.insert_textbox(
        fitz.Rect(50, 85, 545, 130),
        "We have audited the internal financial controls over financial reporting of TestCorp Technologies Limited as of 31st March 2026 "
        "in conjunction with our audit of the standalone financial statements for the year ended on that date. "
        "Our assessment tested 10 key internal control operational areas:",
        fontsize=9, fontname="helv"
    )
    p8_headers = ["Control Objective", "Test Sample Size", "Operating Effectiveness", "Remediation Status"]
    p8_rows = [
        ["Revenue Billing & Contract Invoicing", "45 transactions", "Effective (98.5% match)", "None required"],
        ["Vendor Advance Reconciliation", "28 accounts", "Deficiency flagged in Q2", "Remediated in Q4 FY26"],
        ["Fixed Assets Physical Verification", "120 asset tags", "Effective (100% verified)", "None required"],
        ["Payroll Disbursements & TDS Deduction", "180 employees", "Effective (99.8% compliance)", "None required"],
        ["Treasury & Cash Management Controls", "12 months BRS", "Effective (0 variance)", "None required"],
        ["Related Party Transactions Approval", "100% transactions", "Approved by Audit Committee", "None required"],
        ["Inventory Count & Valuation Controls", "15 warehouses", "Effective (0.12% variance)", "None required"],
        ["IT General Controls & Password Policy", "450 user accounts", "Effective (MFA enforced)", "None required"],
        ["Statutory Dues Remittance (GST/PF/ESI)", "12 monthly filings", "Effective (All on-time)", "None required"],
        ["Financial Closing & Trial Balance Check", "4 quarterly closes", "Effective (Automated)", "None required"],
    ]
    draw_table(p8, 140, p8_headers, p8_rows, [180, 95, 120, 100])

    # =========================================================================
    # PAGE 9: Small-Font Footnotes & Significant Accounting Policies
    # =========================================================================
    p9 = doc.new_page(width=w, height=h)
    draw_header_footer(p9, "Notes to Financial Statements", 9)
    p9.insert_text(fitz.Point(50, 70), "9. Notes to Financial Statements & Accounting Policies (Small Font)", fontsize=13, fontname="hebo", color=(0.1, 0.2, 0.3))

    fn_text = (
        "Note 1: Corporate Information & Statement of Compliance\n"
        "TestCorp Technologies Limited ('the Company') is a public limited company domiciled in India. These financial statements have been prepared in accordance with Ind AS notified under Section 133 of the Companies Act 2013 read with Rule 3 of the Companies (Indian Accounting Standards) Rules 2015.\n\n"
        "Note 2: Critical Estimates and Judgments in Applying Accounting Policies\n"
        "The preparation of financial statements requires management to make judgments, estimates, and assumptions that affect reported amounts. "
        "Depreciation on computers and servers is calculated on straight-line method (SLM) over useful lives of 3 years (rate: 33.33%), office equipment over 5 years (rate: 20.00%), and electrical installations over 10 years (rate: 10.00%). "
        "During FY 2025-26, salvage value was maintained at 5.0% of historical cost. Management reviewed estimated useful lives and confirmed no impairment trigger under Ind AS 36.\n\n"
        "Note 3: Foreign Currency Risk & Derivative Instruments\n"
        "The Company has foreign currency exposure denominated in US Dollars (USD) amounting to $450,000.00 as at 31st March 2026 (previous year: $380,000.00), translated at closing exchange rate of INR 83.45 / USD (previous year: INR 82.20 / USD). "
        "The Company does not enter into forward exchange contracts, leaving an unhedged exposure of INR 3,75,52,500.00 at the balance sheet date. A 1% depreciation of INR would impact P&L by INR 3,75,525.00.\n\n"
        "Note 4: Employee Benefit Obligations (Ind AS 19)\n"
        "The present value of defined benefit gratuity obligation as of 31st March 2026 was INR 18,25,000.00 (previous year: INR 15,40,000.00) based on actuarial valuation using a discount rate of 7.25% per annum and salary escalation rate of 6.50% per annum. "
        "Plan assets held by LIC stood at INR 16,80,000.00, resulting in a net liability of INR 1,45,000.00 recognized in other financial liabilities.\n\n"
        "Note 5: Leases (Ind AS 116)\n"
        "The weighted average incremental borrowing rate applied to lease liabilities as at 31st March 2026 was 8.75% per annum. Total lease payments made during the year were INR 5,40,000.00, of which INR 1,85,000.00 represented interest expense and INR 3,55,000.00 represented principal repayment.\n\n"
        "Note 6: Research & Development Expenses\n"
        "During the year, the Company incurred revenue R&D expenditure of INR 14,50,000.00 (previous year: INR 11,20,000.00), which is charged to the Statement of Profit and Loss under employee benefits and professional fees. No government grants were received against R&D."
    )
    p9.insert_textbox(fitz.Rect(50, 95, 545, 780), fn_text, fontsize=7.8, fontname="helv")

    # =========================================================================
    # PAGE 10: Sign-Off, Auditor Certification & Corporate Governance
    # =========================================================================
    p10 = doc.new_page(width=w, height=h)
    draw_header_footer(p10, "Auditor Sign-off & Certification", 10)
    p10.insert_text(fitz.Point(50, 70), "10. Auditor Certification, Sign-off & Statutory Identifiers", fontsize=14, fontname="hebo", color=(0.1, 0.2, 0.3))
    p10.insert_textbox(
        fitz.Rect(50, 85, 545, 170),
        "Opinion Summary: In our opinion, the Company has, in all material respects, an adequate internal financial controls system over financial reporting "
        "and such internal financial controls were operating effectively as at 31st March 2026, based on the internal control criteria established by the Company.\n"
        "This certificate is issued pursuant to the requirements of the Companies Act 2013 and SEBI (Listing Obligations and Disclosure Requirements) Regulations 2015.",
        fontsize=9.5, fontname="helv"
    )

    # Identifiers table
    p10_headers = ["Statutory Item", "Details / Identification Number", "Verification Status"]
    p10_rows = [
        ["Audit Firm Name", "Sharma Associates, Chartered Accountants", "Registered with ICAI"],
        ["Firm Registration Number", "Firm Regn. No. 107459W", "Active on ICAI Portal"],
        ["Signing Partner", "CA. Ramesh Sharma, B.Com., F.C.A.", "Partner in Practice"],
        ["Membership Number", "Mem. No. 047459", "Fellow Member since 2008"],
        ["Unique Document Identification", "UDIN: 26047459AAAAAB1234", "Generated on 22/04/2026"],
        ["Company Permanent Account Number", "PAN: AAACT1234F", "Income Tax Department"],
        ["Corporate Identity Number", "CIN: L72200TG2015PLC098765", "Ministry of Corporate Affairs"],
        ["Goods & Services Tax Number", "GSTIN: 36AAACT1234F1Z8", "Active (Telangana Jurisdiction)"],
        ["Signing Date & Place", "Date: 22nd April 2026 | Place: Hyderabad", "Duly Executed"],
    ]
    draw_table(p10, 185, p10_headers, p10_rows, [180, 200, 115], row_height=22)

    # Signatures block
    p10.insert_text(fitz.Point(50, 430), "For and on behalf of the Board of Directors", fontsize=10, fontname="hebo")
    p10.insert_text(fitz.Point(50, 480), "Dr. Vikram Rao — Managing Director (DIN: 01234567)", fontsize=9, fontname="helv")
    p10.insert_text(fitz.Point(50, 500), "Sunita Reddy — Whole-time Director & CFO (DIN: 02345678)", fontsize=9, fontname="helv")
    p10.insert_text(fitz.Point(50, 520), "Date: 22nd April 2026 | Place: Hyderabad", fontsize=9, fontname="helv")

    p10.insert_text(fitz.Point(330, 430), "For Sharma Associates, Chartered Accountants", fontsize=10, fontname="hebo")
    p10.insert_text(fitz.Point(330, 480), "CA. Ramesh Sharma — Partner", fontsize=9, fontname="helv")
    p10.insert_text(fitz.Point(330, 500), "Firm Regn. No. 107459W | Mem. No. 047459", fontsize=9, fontname="helv")
    p10.insert_text(fitz.Point(330, 520), "UDIN: 26047459AAAAAB1234", fontsize=9, fontname="hebo")

    page_count = len(doc)
    doc.save(output_path)
    doc.close()
    print(f"Generated 10-page corpus at {output_path} ({page_count} pages)")

if __name__ == "__main__":
    generate_10page_pdf("sample_docs/Synthetic_Audit_Corpus_10Page.pdf")
