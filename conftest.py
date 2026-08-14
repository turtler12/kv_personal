"""Repository-wide pytest setup for public ``python -m router`` subprocesses."""

from __future__ import annotations

import os
import sys
from pathlib import Path


RESEARCH_ROOT = Path(__file__).resolve().parent / "research"
RESEARCH_PATH = str(RESEARCH_ROOT)

if RESEARCH_PATH not in sys.path:
    sys.path.insert(0, RESEARCH_PATH)

pythonpath = os.environ.get("PYTHONPATH", "")
pythonpath_entries = [entry for entry in pythonpath.split(os.pathsep) if entry]
if RESEARCH_PATH not in pythonpath_entries:
    os.environ["PYTHONPATH"] = os.pathsep.join((RESEARCH_PATH, *pythonpath_entries))
