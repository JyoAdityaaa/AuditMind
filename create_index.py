import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from core.search import ensure_payload_indexes

if __name__ == "__main__":
    ensure_payload_indexes()
    print("Payload indexes ensured.")
