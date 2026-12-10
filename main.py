"""Convenience launcher: ``python main.py [options]``."""

from __future__ import annotations

import sys
from pathlib import Path

# Make the ``src`` layout importable without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from air_mouse.app import main  # noqa: E402  (import after sys.path setup)

if __name__ == "__main__":
    raise SystemExit(main())
