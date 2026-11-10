"""Register the exact KVT tau2 agent in locally spawned tau2 workers.

Python imports ``sitecustomize`` during interpreter startup when this directory is
on ``PYTHONPATH``. The campaign enables registration explicitly so unrelated
Python processes remain untouched.
"""
from __future__ import annotations

import os

if os.environ.get("TAU2_REGISTER_EXACT_KVT_AGENT") == "1":
    from tau2_mapped_agent import register

    register()
