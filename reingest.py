import os
import sys
import requests
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("API_KEY")
if not api_key:
    print("Error: API_KEY is missing from environment or .env. Exiting.")
    sys.exit(1)

headers = {"X-API-Key": api_key}

try:
    with open("data/RagTest-Independent-Auditors-Report1.pdf", "rb") as f:
        files = {"file": ("RagTest-Independent-Auditors-Report1.pdf", f, "application/pdf")}
        res = requests.post("http://127.0.0.1:8000/upload", files=files, headers=headers, timeout=300)
        print("Upload Result:", res.status_code, res.text)
except Exception as e:
    print("Upload Failed:", e)
