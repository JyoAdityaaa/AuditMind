"""
tests/test_auth_flow.py — Comprehensive integration test for AuditMind authentication.

Requirements:
  - Uses the `requests` library against http://127.0.0.1:8000
  - Reads ADMIN_USERNAME and ADMIN_PASSWORD from environment (defaults to admin / changeme_at_least_10_chars)
  - Checks, each printing PASS or FAIL:
      1. Anonymous POST /ask returns 401
      2. Anonymous GET /app redirects to /login (302)
      3. Wrong password gives generic message and 6th attempt returns 429
      4. Admin login and GET /api/auth/me
      5. Admin creates reviewer and user accounts
      6. User gets 403 on POST /upload, DELETE /documents, POST /cache/confirm, and GET /api/admin/users
      7. Reviewer gets 403 on POST /upload and passes the permission check on POST /cache/confirm
      8. GET /history returns only caller's entries
      9. Logout invalidates session
     10. Last active admin cannot be deactivated
     11. /pdfs/<file> is not publicly reachable and /pdf/<file> requires login (401)
     12. /docs, /redoc, /openapi.json require admin access (anon -> 401/302, user -> 403, admin -> 200)
  - Never calls destructive endpoints against live data
  - Deactivates temporary test accounts at cleanup
"""

import os
import sys
import time
import uuid
import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("TEST_BASE_URL", "http://127.0.0.1:8000")
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "changeme_at_least_10_chars")

PASSED = 0
FAILED = 0


def record_result(check_num: int, title: str, passed: bool, detail: str = ""):
    global PASSED, FAILED
    status = "PASS" if passed else "FAIL"
    if passed:
        PASSED += 1
    else:
        FAILED += 1
    msg = f"Check {check_num:02d}: [{status}] {title}"
    if detail:
        msg += f" — {detail}"
    print(msg)


def run_tests():
    global PASSED, FAILED
    print("=" * 65)
    print(f"AuditMind Auth Integration Test Suite — Target: {BASE_URL}")
    print("=" * 65)

    # 1. Anonymous POST /ask returns 401
    try:
        r = requests.post(f"{BASE_URL}/ask", json={"question": "What is the capital?"}, timeout=10)
        passed = (r.status_code == 401)
        record_result(1, "Anonymous POST /ask returns 401", passed, f"status={r.status_code}")
    except Exception as e:
        record_result(1, "Anonymous POST /ask returns 401", False, f"error={e}")

    # 2. Anonymous GET /app redirects to /login (302)
    try:
        r = requests.get(f"{BASE_URL}/app", allow_redirects=False, timeout=10)
        loc = r.headers.get("Location", "")
        passed = (r.status_code == 302 and "/login" in loc)
        record_result(2, "Anonymous GET /app redirects to /login", passed, f"status={r.status_code}, Location={loc}")
    except Exception as e:
        record_result(2, "Anonymous GET /app redirects to /login", False, f"error={e}")

    # 3. Wrong password gives generic error and 6th attempt returns 429
    try:
        probe_user = f"probe_{uuid.uuid4().hex[:6]}"
        attempts_401 = 0
        got_429 = False
        generic_msg = False
        for i in range(1, 7):
            r = requests.post(
                f"{BASE_URL}/api/auth/login",
                json={"username": probe_user, "password": "wrongpassword123"},
                timeout=10,
            )
            data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            if i <= 5:
                if r.status_code == 401:
                    attempts_401 += 1
                    if data.get("detail") == "Invalid username or password.":
                        generic_msg = True
            elif i == 6:
                if r.status_code == 429 and "Too many failed" in data.get("detail", ""):
                    got_429 = True
        passed = (attempts_401 == 5 and generic_msg and got_429)
        record_result(
            3,
            "Wrong password gives generic error and 6th attempt returns 429",
            passed,
            f"401_count={attempts_401}/5, generic_msg={generic_msg}, 429_on_6th={got_429}",
        )
    except Exception as e:
        record_result(3, "Wrong password gives generic error and 6th attempt returns 429", False, f"error={e}")

    # 4. Admin login and GET /api/auth/me
    admin_session = requests.Session()
    try:
        r = admin_session.post(
            f"{BASE_URL}/api/auth/login",
            json={"username": ADMIN_USERNAME, "password": ADMIN_PASSWORD},
            timeout=10,
        )
        login_ok = (r.status_code == 200 and r.json().get("role") == "admin")
        r_me = admin_session.get(f"{BASE_URL}/api/auth/me", timeout=10)
        me_ok = (r_me.status_code == 200 and r_me.json().get("role") == "admin")
        passed = (login_ok and me_ok)
        record_result(4, "Admin login and GET /api/auth/me", passed, f"role={r_me.json().get('role') if me_ok else 'err'}")
    except Exception as e:
        record_result(4, "Admin login and GET /api/auth/me", False, f"error={e}")
        print("CRITICAL: Admin login failed. Cannot continue role tests.")
        return

    # 5. Admin creates a reviewer and a user
    rev_username = f"test_rev_{uuid.uuid4().hex[:6]}"
    usr_username = f"test_usr_{uuid.uuid4().hex[:6]}"
    test_password = "Password123!"
    rev_id = None
    usr_id = None
    try:
        r_rev = admin_session.post(
            f"{BASE_URL}/api/admin/users",
            json={"username": rev_username, "password": test_password, "role": "reviewer"},
            timeout=10,
        )
        r_usr = admin_session.post(
            f"{BASE_URL}/api/admin/users",
            json={"username": usr_username, "password": test_password, "role": "user"},
            timeout=10,
        )
        rev_id = r_rev.json().get("id") if r_rev.status_code == 201 else None
        usr_id = r_usr.json().get("id") if r_usr.status_code == 201 else None
        passed = (r_rev.status_code == 201 and r_usr.status_code == 201)
        record_result(5, "Admin creates a reviewer and a user", passed, f"rev_id={rev_id}, usr_id={usr_id}")
    except Exception as e:
        record_result(5, "Admin creates a reviewer and a user", False, f"error={e}")

    # 6. User account gets 403 on POST /upload, DELETE /documents, POST /cache/confirm, and /api/admin/users
    user_session = requests.Session()
    try:
        r_login = user_session.post(
            f"{BASE_URL}/api/auth/login",
            json={"username": usr_username, "password": test_password},
            timeout=10,
        )
        # 6a: POST /upload -> 403
        r_up = user_session.post(f"{BASE_URL}/upload", timeout=10)
        # 6b: DELETE /documents -> 403
        r_del = user_session.delete(f"{BASE_URL}/documents", timeout=10)
        # 6c: POST /cache/confirm -> 403
        r_conf = user_session.post(f"{BASE_URL}/cache/confirm", json={"response_id": "probe"}, timeout=10)
        # 6d: GET /api/admin/users -> 403
        r_adm = user_session.get(f"{BASE_URL}/api/admin/users", timeout=10)

        passed = (
            r_login.status_code == 200
            and r_up.status_code == 403
            and r_del.status_code == 403
            and r_conf.status_code == 403
            and r_adm.status_code == 403
        )
        record_result(
            6,
            "User account gets 403 on upload, delete, cache-confirm, and admin",
            passed,
            f"upload={r_up.status_code}, delete={r_del.status_code}, confirm={r_conf.status_code}, admin={r_adm.status_code}",
        )
    except Exception as e:
        record_result(6, "User account gets 403 on protected routes", False, f"error={e}")

    # 7. Reviewer gets 403 on POST /upload and passes the permission check on POST /cache/confirm
    reviewer_session = requests.Session()
    try:
        r_login = reviewer_session.post(
            f"{BASE_URL}/api/auth/login",
            json={"username": rev_username, "password": test_password},
            timeout=10,
        )
        r_up = reviewer_session.post(f"{BASE_URL}/upload", timeout=10)
        # POST /cache/confirm: Reviewer has permission, so middleware passes it through.
        # Handler checks response_id and returns 404 (not found) instead of 403 (forbidden).
        r_conf = reviewer_session.post(f"{BASE_URL}/cache/confirm", json={"response_id": "nonexistent-probe-id"}, timeout=10)
        passed = (
            r_login.status_code == 200
            and r_up.status_code == 403
            and r_conf.status_code != 403  # Passed permission check!
        )
        record_result(
            7,
            "Reviewer gets 403 on upload and passes permission check on cache confirm",
            passed,
            f"upload={r_up.status_code}, confirm={r_conf.status_code} (permission passed, not 403)",
        )
    except Exception as e:
        record_result(7, "Reviewer gets 403 on upload and passes cache confirm check", False, f"error={e}")

    # 8. GET /history returns only caller's entries (meaningful isolation between non-admin accounts)
    try:
        user_q = f"Question from user {usr_username}"
        rev_q = f"Question from reviewer {rev_username}"

        # Post distinct queries under user and reviewer sessions to populate per-user history
        usr_payload = {
            "question": user_q,
            "history": [],
            "document_id": None,
            "selected_doc_ids": None,
            "skip_cache": False,
            "regenerate": False,
        }
        r_ask_usr = user_session.post(f"{BASE_URL}/ask", json=usr_payload, timeout=30)
        print(f"  [Check 08] /ask (user) status={r_ask_usr.status_code}, body={r_ask_usr.text[:300]}")

        # 3-second pause between calls to avoid free-tier rate limits
        time.sleep(3)

        rev_payload = {
            "question": rev_q,
            "history": [],
            "document_id": None,
            "selected_doc_ids": None,
            "skip_cache": False,
            "regenerate": False,
        }
        r_ask_rev = reviewer_session.post(f"{BASE_URL}/ask", json=rev_payload, timeout=30)
        print(f"  [Check 08] /ask (reviewer) status={r_ask_rev.status_code}, body={r_ask_rev.text[:300]}")

        r_admin_hist = admin_session.get(f"{BASE_URL}/history", timeout=10)
        r_user_hist = user_session.get(f"{BASE_URL}/history", timeout=10)
        r_rev_hist = reviewer_session.get(f"{BASE_URL}/history", timeout=10)

        user_items = r_user_hist.json() if r_user_hist.status_code == 200 and r_user_hist.headers.get("content-type", "").startswith("application/json") else []
        rev_items = r_rev_hist.json() if r_rev_hist.status_code == 200 and r_rev_hist.headers.get("content-type", "").startswith("application/json") else []

        user_questions = [h.get("question") for h in user_items]
        rev_questions = [h.get("question") for h in rev_items]

        # The check must FAIL if either call returns anything other than 200,
        # and must FAIL if either account sees the other account's question in GET /history.
        ask_calls_ok = (r_ask_usr.status_code == 200 and r_ask_rev.status_code == 200)
        history_status_ok = (r_user_hist.status_code == 200 and r_rev_hist.status_code == 200 and r_admin_hist.status_code == 200)
        user_has_own = (user_q in user_questions)
        user_no_rev = (rev_q not in user_questions)
        rev_has_own = (rev_q in rev_questions)
        rev_no_user = (user_q not in rev_questions)

        passed = bool(
            ask_calls_ok
            and history_status_ok
            and user_has_own
            and user_no_rev
            and rev_has_own
            and rev_no_user
        )
        detail = (
            f"usr_status={r_ask_usr.status_code}, rev_status={r_ask_rev.status_code}, "
            f"user_has_own={user_has_own}, user_no_rev={user_no_rev}, "
            f"rev_has_own={rev_has_own}, rev_no_user={rev_no_user}"
        )

        record_result(8, "GET /history returns only caller's entries", passed, detail)
    except Exception as e:
        record_result(8, "GET /history returns only caller's entries", False, f"error={e}")

    # 9. Logout invalidates session
    try:
        logout_session = requests.Session()
        logout_session.post(
            f"{BASE_URL}/api/auth/login",
            json={"username": rev_username, "password": test_password},
            timeout=10,
        )
        r_me_before = logout_session.get(f"{BASE_URL}/api/auth/me", timeout=10)
        r_logout = logout_session.post(f"{BASE_URL}/api/auth/logout", timeout=10)
        logout_data = r_logout.json() if r_logout.headers.get("content-type", "").startswith("application/json") else {}
        r_me_after = logout_session.get(f"{BASE_URL}/api/auth/me", timeout=10)

        # Anonymous / missing-session logout must also succeed with 200 and ok: True
        r_anon_logout = requests.post(f"{BASE_URL}/api/auth/logout", timeout=10)
        anon_logout_data = r_anon_logout.json() if r_anon_logout.headers.get("content-type", "").startswith("application/json") else {}

        passed = (
            r_me_before.status_code == 200
            and r_logout.status_code == 200
            and logout_data.get("ok") is True
            and r_me_after.status_code == 401
            and r_anon_logout.status_code == 200
            and anon_logout_data.get("ok") is True
        )
        record_result(
            9,
            "Logout invalidates session and handles missing session",
            passed,
            f"before={r_me_before.status_code}, logout={r_logout.status_code} (ok={logout_data.get('ok')}), after={r_me_after.status_code}, anon_logout={r_anon_logout.status_code}",
        )
    except Exception as e:
        record_result(9, "Logout invalidates session", False, f"error={e}")

    # 10. Last active admin cannot be deactivated
    try:
        me_admin = admin_session.get(f"{BASE_URL}/api/auth/me", timeout=10).json()
        admin_id = me_admin.get("user_id")
        r_deactivate = admin_session.patch(
            f"{BASE_URL}/api/admin/users/{admin_id}",
            json={"is_active": False},
            timeout=10,
        )
        passed = (
            r_deactivate.status_code == 403
            and "Cannot deactivate the last active admin" in r_deactivate.json().get("detail", "")
        )
        record_result(
            10,
            "Last active admin cannot be deactivated",
            passed,
            f"status={r_deactivate.status_code}, detail={r_deactivate.json().get('detail')}",
        )
    except Exception as e:
        record_result(10, "Last active admin cannot be deactivated", False, f"error={e}")

    # 11. /pdfs/<file> is not publicly reachable and /pdf/<file> requires login (401)
    try:
        # Anonymous /pdfs/<file> -> not 200 (returns 401 or 404, never 200)
        r_pdfs = requests.get(f"{BASE_URL}/pdfs/any_test_doc.pdf", timeout=10)
        pdfs_blocked = (r_pdfs.status_code in (401, 404))

        # Anonymous /pdf/<file> -> 401
        r_pdf = requests.get(f"{BASE_URL}/pdf/any_test_doc.pdf", timeout=10)
        pdf_requires_login = (r_pdf.status_code == 401)

        # Authenticated /pdf/<file> -> 404 if file missing, but NOT 401!
        r_pdf_auth = admin_session.get(f"{BASE_URL}/pdf/any_test_doc.pdf", timeout=10)
        pdf_auth_allowed = (r_pdf_auth.status_code != 401)

        passed = (pdfs_blocked and pdf_requires_login and pdf_auth_allowed)
        record_result(
            11,
            "/pdfs/<file> is not publicly reachable and /pdf/<file> requires login",
            passed,
            f"/pdfs={r_pdfs.status_code}, anon /pdf={r_pdf.status_code}, auth /pdf={r_pdf_auth.status_code}",
        )
    except Exception as e:
        record_result(11, "/pdfs/<file> is not publicly reachable and /pdf/<file> requires login", False, f"error={e}")

    # 12. /docs, /redoc, /openapi.json require admin access
    try:
        # Anonymous checks:
        # /openapi.json is an API path -> returns 401 JSON
        r_anon_openapi = requests.get(f"{BASE_URL}/openapi.json", timeout=10)
        anon_openapi_ok = (r_anon_openapi.status_code == 401)

        # /docs and /redoc are browser HTML paths -> redirect (302) to /login
        r_anon_docs = requests.get(f"{BASE_URL}/docs", allow_redirects=False, timeout=10)
        anon_docs_loc = r_anon_docs.headers.get("Location", "")
        anon_docs_ok = (r_anon_docs.status_code == 302 and "/login" in anon_docs_loc)

        r_anon_redoc = requests.get(f"{BASE_URL}/redoc", allow_redirects=False, timeout=10)
        anon_redoc_loc = r_anon_redoc.headers.get("Location", "")
        anon_redoc_ok = (r_anon_redoc.status_code == 302 and "/login" in anon_redoc_loc)

        # Non-admin user role checks -> 403 Forbidden
        r_user_openapi = user_session.get(f"{BASE_URL}/openapi.json", timeout=10)
        user_openapi_ok = (r_user_openapi.status_code == 403)

        r_user_docs = user_session.get(f"{BASE_URL}/docs", allow_redirects=False, timeout=10)
        user_docs_ok = (r_user_docs.status_code == 403)

        r_user_redoc = user_session.get(f"{BASE_URL}/redoc", allow_redirects=False, timeout=10)
        user_redoc_ok = (r_user_redoc.status_code == 403)

        # Admin role checks -> 200 OK
        r_admin_openapi = admin_session.get(f"{BASE_URL}/openapi.json", timeout=10)
        admin_openapi_ok = (r_admin_openapi.status_code == 200)

        r_admin_docs = admin_session.get(f"{BASE_URL}/docs", timeout=10)
        admin_docs_ok = (r_admin_docs.status_code == 200)

        r_admin_redoc = admin_session.get(f"{BASE_URL}/redoc", timeout=10)
        admin_redoc_ok = (r_admin_redoc.status_code == 200)

        passed = (
            anon_openapi_ok
            and anon_docs_ok
            and anon_redoc_ok
            and user_openapi_ok
            and user_docs_ok
            and user_redoc_ok
            and admin_openapi_ok
            and admin_docs_ok
            and admin_redoc_ok
        )
        record_result(
            12,
            "Docs routes require admin access (/docs, /redoc, /openapi.json)",
            passed,
            f"anon(openapi={r_anon_openapi.status_code}, docs={r_anon_docs.status_code}), "
            f"user(openapi={r_user_openapi.status_code}, docs={r_user_docs.status_code}), "
            f"admin(openapi={r_admin_openapi.status_code}, docs={r_admin_docs.status_code})",
        )
    except Exception as e:
        record_result(12, "Docs routes require admin access (/docs, /redoc, /openapi.json)", False, f"error={e}")

    # Cleanup: deactivate temporary test accounts
    print("-" * 65)
    print("Cleanup: Deactivating temporary test accounts...")
    for uid, uname in [(rev_id, rev_username), (usr_id, usr_username)]:
        if uid:
            try:
                r_clean = admin_session.patch(
                    f"{BASE_URL}/api/admin/users/{uid}",
                    json={"is_active": False},
                    timeout=10,
                )
                print(f"  Deactivated user {uname} (id={uid}): status={r_clean.status_code}")
            except Exception as ce:
                print(f"  Warning: failed to deactivate {uname} (id={uid}): {ce}")

    print("=" * 65)
    print(f"Test Run Summary: {PASSED} PASSED, {FAILED} FAILED out of 12 checks.")
    print("=" * 65)


if __name__ == "__main__":
    run_tests()

