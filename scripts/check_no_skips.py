#!/usr/bin/env python3
"""Fail unless a pytest JUnit report ran at least N tests and skipped none.

Usage: python scripts/check_no_skips.py REPORT.xml MIN_TESTS
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def main(argv: list[str]) -> int:
    """Check the report named in ``argv``; return the exit code."""
    report, minimum = Path(argv[1]), int(argv[2])
    root = ET.fromstring(report.read_text(encoding="utf-8"))  # noqa: S314
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    tests = sum(int(suite.get("tests", 0)) for suite in suites)
    skipped = sum(int(suite.get("skipped", 0)) for suite in suites)
    if skipped or tests < minimum:
        sys.stderr.write(f"error: {tests} tests ran (need {minimum}), {skipped} skipped\n")
        return 1
    sys.stdout.write(f"{tests} tests ran, none skipped\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
