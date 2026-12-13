"""Load secrets from the .env file in the project root.

Import this module (it runs on import) before anything that needs
ANTHROPIC_API_KEY or HF_TOKEN. Values are never printed or logged.
"""
from __future__ import annotations

import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_ENV_FILE = _ROOT / ".env"

try:
    from dotenv import load_dotenv
    load_dotenv(_ENV_FILE, override=False)
except ImportError:  # python-dotenv not installed yet: fall back to a tiny parser
    if _ENV_FILE.exists():
        for line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def get_secret(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None
