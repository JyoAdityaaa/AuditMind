"""
conftest.py — Project-level pytest configuration.

Adds the project root to sys.path so that `import core.*` and `import main`
work without installing the package.
"""
import sys
import os

# Ensure the project root (directory containing this file) is on sys.path
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
