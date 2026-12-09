"""Ensure vendored Space helpers stay byte-for-byte identical to src/ere/."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDORED = ("split.py", "parse_releases.py", "scoring.py")


def test_space_ere_min_matches_src():
    for name in VENDORED:
        src = ROOT / "src" / "ere" / name
        dst = ROOT / "space" / "ere_min" / name
        assert dst.exists(), f"Missing vendored copy: {dst}"
        assert dst.read_bytes() == src.read_bytes(), (
            f"space/ere_min/{name} differs from src/ere/{name}; copy the latest version from src/ere/."
        )


def test_space_ere_min_imports_standalone():
    space_dir = str(ROOT / "space")
    if space_dir not in sys.path:
        sys.path.insert(0, space_dir)
    from ere.split import prompt as src_prompt

    ere_min_split = importlib.import_module("ere_min.split")
    importlib.import_module("ere_min.parse_releases")
    importlib.import_module("ere_min.scoring")
    assert ere_min_split.prompt("Revenue $100M") == src_prompt("Revenue $100M")
