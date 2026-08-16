#!/usr/bin/env python3
"""Compatibility entry point for the hardened complete rank-sweep analysis."""

from __future__ import annotations

from pathlib import Path

from analyze_complete_rank_sweep import main


if __name__ == "__main__":
    main(
        output_path=Path(__file__).resolve().parent / "full_summary.json",
        schema_version="kv-transfer-30b-residual-full-rank-sweep/v1",
    )
