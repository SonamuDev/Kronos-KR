"""Convenience root runner for Kronos-KR (safe with non-ASCII workspace paths on Windows)."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kronos_kr.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
