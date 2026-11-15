import requests

try:
    with open("data/RagTest-Independent-Auditors-Report1.pdf", "rb") as f:
        files = {"file": ("RagTest-Independent-Auditors-Report1.pdf", f, "application/pdf")}
        res = requests.post("http://127.0.0.1:8000/upload", files=files, timeout=300)
        print("Upload Result:", res.status_code, res.text)
except Exception as e:
    print("Upload Failed:", e)
