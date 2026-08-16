#!/usr/bin/env python3
"""Compatibility wrapper for the public Thinking-evidence analysis CLI."""

from router.research.real_kv_transfer.thinking_evidence import main


if __name__ == "__main__":
    raise SystemExit(main())
