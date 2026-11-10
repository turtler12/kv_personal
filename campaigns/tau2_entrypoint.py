#!/usr/bin/env python3
"""tau2 CLI entrypoint that registers this campaign's documented custom agent."""
from __future__ import annotations

from tau2.cli import main
from tau2_mapped_agent import register

if __name__ == "__main__":
    register()
    main()
