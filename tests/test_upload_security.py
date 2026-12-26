import os

import pytest
from fastapi.testclient import TestClient

import core.db as db_mod
import main as main_mod
from core.auth import hash_password


@pytest.fixture
def sec_env(tmp_path, monkeypatch):
    orig_db = db_mod.get_db_path()
    orig_cwd = os.getcwd()
    work = tmp_path / "sec_work"
    (work / "data").mkdir(parents=True)
    (work / "temp").mkdir(parents=True)
    (work / "db").mkdir(parents=True)
    db_file = str(work / "db" / "sec.db")
    db_mod.set_db_path(db_file)
    db_mod.init_db()

    admin_id = db_mod.create_user("sec_admin", hash_password("AdminPass123!"), "admin")
    rev_id = db_mod.create_user("sec_rev", hash_password("ReviewerPass123!"), "reviewer")
    usr_id = db_mod.create_user("sec_user", hash_password("RegularPass123!"), "user")

    monkeypatch.setattr("main.start_worker", lambda: None)
    monkeypatch.setattr("main.create_job", lambda **kw: kw.get("job_id", "job-sec"))
    monkeypatch.setattr(main_mod, "check_api_key", lambda k: k == "sec-test-service-key")
    monkeypatch.chdir(work)
    try:
        yield {
            "work": work,
            "data_dir": work / "data",
            "temp_dir": work / "temp",
            "admin_id": admin_id,
            "rev_id": rev_id,
            "usr_id": usr_id,
        }
    finally:
        os.chdir(orig_cwd)
        db_mod.set_db_path(orig_db)


def _login_client(username, password):
    c = TestClient(main_mod.app)
    r = c.post("/api/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200
    return c


def test_upload_and_delete_auth_and_role_access_control(sec_env):
    anon = TestClient(main_mod.app)
    assert anon.post("/upload", files={"file": ("a.pdf", b"%PDF-1.4 ok", "application/pdf")}).status_code == 401
    assert anon.get("/upload/status/some-id").status_code == 401
    assert anon.delete("/documents").status_code == 401
    assert anon.get("/pdf/a.pdf").status_code == 401

    user_c = _login_client("sec_user", "RegularPass123!")
    assert user_c.post("/upload", files={"file": ("a.pdf", b"%PDF-1.4 ok", "application/pdf")}).status_code == 403
    assert user_c.delete("/documents").status_code == 403

    rev_c = _login_client("sec_rev", "ReviewerPass123!")
    assert rev_c.post("/upload", files={"file": ("a.pdf", b"%PDF-1.4 ok", "application/pdf")}).status_code == 403
    assert rev_c.delete("/documents").status_code == 403

    admin_c = _login_client("sec_admin", "AdminPass123!")
    r_ok = admin_c.post("/upload", files={"file": ("valid_doc.pdf", b"%PDF-1.4\n1 0 obj\n", "application/pdf")})
    assert r_ok.status_code == 202


def test_upload_status_owner_or_admin_only(sec_env, monkeypatch):
    monkeypatch.setattr(
        main_mod,
        "get_job",
        lambda jid: {"job_id": jid, "user_id": sec_env["rev_id"], "filename": "x.pdf", "status": "queued", "stage": "queued", "pages_done": 0, "pages_total": 1, "warnings": [], "error": None},
    )
    user_c = _login_client("sec_user", "RegularPass123!")
    rev_c = _login_client("sec_rev", "ReviewerPass123!")
    admin_c = _login_client("sec_admin", "AdminPass123!")

    assert user_c.get("/upload/status/job-1").status_code == 403
    assert rev_c.get("/upload/status/job-1").status_code == 200
    assert admin_c.get("/upload/status/job-1").status_code == 200


@pytest.mark.parametrize(
    "bad_name",
    [
        "../../etc/passwd.pdf",
        "..\\..\\evil.pdf",
        "..%2f..%2fevil.pdf",
        "dir/sub/doc.pdf",
        "doc\x00.pdf",
        "doc%00.pdf",
        ".hidden.pdf",
        ".backup_job123_real.pdf",
        "CON.pdf",
        "nul.txt",
        "COM1.pdf",
        "report:stream.pdf",
        "report.pdf.",
        "report.pdf ",
        "a" * 185 + ".pdf",
        "payload.exe",
        "report.html",
    ],
)
def test_upload_and_pdf_route_reject_dangerous_filenames(sec_env, bad_name):
    admin_c = _login_client("sec_admin", "AdminPass123!")
    r = admin_c.post("/upload", files={"file": (bad_name, b"%PDF-1.4 payload", "application/pdf")})
    assert r.status_code == 400
    assert list(sec_env["data_dir"].iterdir()) == []

    if "\x00" not in bad_name:
        r_get = admin_c.get(f"/pdf/{bad_name}")
        assert r_get.status_code in (400, 404)


def test_validate_document_filename_direct_nul_and_percent_literal():
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        main_mod._validate_document_filename("doc\x00.pdf", {".pdf"}, "bad")
    assert exc.value.status_code == 400
    assert main_mod._validate_document_filename("report_50%_tax.pdf", {".pdf"}, "bad") == "report_50%_tax.pdf"


def test_is_within_dir_blocks_sibling_prefix():
    assert main_mod._is_within_dir("/tmp/data_evil", "/tmp/data_evil/doc.pdf") is True
    assert main_mod._is_within_dir("/tmp/data", "/tmp/data_evil/doc.pdf") is False


def test_upload_validates_content_magic_bytes_and_preserves_existing_copy(sec_env, monkeypatch):
    existing = sec_env["data_dir"] / "report.pdf"
    existing.write_bytes(b"%PDF-1.4 original good document")
    admin_c = _login_client("sec_admin", "AdminPass123!")

    # Empty upload rejected; existing copy preserved and staging cleaned
    r_empty = admin_c.post("/upload", files={"file": ("report.pdf", b"", "application/pdf")})
    assert r_empty.status_code == 400
    assert existing.read_bytes() == b"%PDF-1.4 original good document"

    # Executable / HTML spoofing .pdf extension rejected synchronously
    for fake_bytes in (b"MZ\x90\x00executable", b"<html><script>alert(1)</script></html>", b"not a pdf"):
        r_fake = admin_c.post("/upload", files={"file": ("report.pdf", fake_bytes, "application/pdf")})
        assert r_fake.status_code == 400
        assert existing.read_bytes() == b"%PDF-1.4 original good document"

    # Binary bytes spoofing .txt rejected cleanly
    r_bin_txt = admin_c.post("/upload", files={"file": ("bad.txt", b"\x00\xff\xfe\x00binary", "text/plain")})
    assert r_bin_txt.status_code == 400
    assert not (sec_env["data_dir"] / "bad.txt").exists()

    # Valid UTF-8 text accepted
    r_txt = admin_c.post("/upload", files={"file": ("notes.txt", b"Section 1\nValid audit note.\n", "text/plain")})
    assert r_txt.status_code == 202

    # Over-limit upload rejected and no .tmp files left behind
    monkeypatch.setattr(main_mod, "MAX_UPLOAD_BYTES", 64)
    r_big = admin_c.post("/upload", files={"file": ("big.pdf", b"%PDF-1.4 " + (b"x" * 100), "application/pdf")})
    assert r_big.status_code == 400
    assert not any(p.name.startswith(".upload_") for p in sec_env["data_dir"].iterdir())


def test_errors_and_health_do_not_leak_paths_or_cluster_urls(sec_env, monkeypatch):
    admin_c = _login_client("sec_admin", "AdminPass123!")

    def _boom_replace(src, dst):
        raise OSError(f"Permission denied at C:\\secret\\internal\\{dst}")

    monkeypatch.setattr(main_mod.os, "replace", _boom_replace)
    r_up = admin_c.post("/upload", files={"file": ("err.pdf", b"%PDF-1.4 ok", "application/pdf")})
    assert r_up.status_code == 500
    assert "C:\\secret" not in r_up.text
    assert r_up.json()["detail"] == "Failed to save uploaded file."

    class _BoomQC:
        def __init__(self, *a, **kw):
            pass

        def get_collections(self):
            raise RuntimeError("https://secret-qdrant-host.cloud:6333?api_key=supersecret")

        def delete(self, *a, **kw):
            raise RuntimeError("https://secret-qdrant-host.cloud:6333 failed")

    monkeypatch.setattr(main_mod, "QdrantClient", _BoomQC)
    r_del_one = admin_c.delete("/documents/doc_1")
    assert r_del_one.status_code == 500
    assert "secret-qdrant-host" not in r_del_one.text

    r_del_all = admin_c.delete("/documents")
    assert r_del_all.status_code == 500
    assert "secret-qdrant-host" not in r_del_all.text

    monkeypatch.setenv("QDRANT_URL", "https://secret-qdrant-host.cloud:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "supersecret")
    monkeypatch.setattr("qdrant_client.QdrantClient", _BoomQC)
    r_health = TestClient(main_mod.app).get("/health")
    assert r_health.status_code == 503
    assert "secret-qdrant-host" not in r_health.text
    assert "supersecret" not in r_health.text
    assert r_health.json()["components"]["qdrant"] == "unreachable"
