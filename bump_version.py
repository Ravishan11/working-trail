#!/usr/bin/env python
"""Set the build version in every place it appears, from one command.

    python bump_version.py AstaOct14V1

config.py's VERSION is the single source of truth at runtime - the dashboard badge
and page title already render from it over the websocket. The other files below are
static text (launchers, README, tests) that cannot read it, so this script rewrites
them together. tests/test_core.py::test_version_string_is_consistent_everywhere
fails if any of them drifts, so a missed bump is caught by the suite rather than
noticed weeks later in a screenshot.
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent
# Files carrying the version as literal text. The dashboard is deliberately NOT here:
# its badge is filled in at runtime from config.VERSION.
TARGETS = ("config.py", "README.md", "start.bat", "installation.bat", "backtest.bat",
           "tests/test_core.py")
PATTERN = re.compile(r"\bAstra?[_A-Za-z0-9]*Oct\d{2}[_A-Za-z0-9]*\b")


def current() -> str:
    m = re.search(r'^VERSION\s*=\s*"([^"]+)"', (ROOT / "config.py").read_text(), re.M)
    if not m:
        raise SystemExit("could not find VERSION in config.py")
    return m.group(1)


def bump(new: str) -> int:
    old = current()
    if new == old:
        print(f"already {new}")
        return 0
    changed = 0
    for name in TARGETS:
        p = ROOT / name
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        # Replace only the CURRENT version, so historical names in release notes and
        # old section headings in the tests stay as they were.
        if old in text:
            p.write_text(text.replace(old, new), encoding="utf-8")
            changed += 1
            print(f"  {name}")
    print(f"{old} -> {new} ({changed} files)")
    print("Remember to add a RELEASE_NOTES_<version>.txt describing what changed.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"current version: {current()}")
        raise SystemExit("usage: python bump_version.py <NewVersion>")
    raise SystemExit(bump(sys.argv[1]))
