"""Show your progress: per-topic mastery, weak topics, reviews due.

Usage:  python scripts\\progress.py [--user student]
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401
from _cli import print_report

from src.services import make_progress


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="student")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    print_report(make_progress().report(args.user))


if __name__ == "__main__":
    main()
