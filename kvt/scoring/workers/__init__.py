"""Scorer worker scripts, run as ``<env>/venv/bin/python -I <worker> in.jsonl out.jsonl`` inside their scorer
environment (``kvt.scoring.harness``); they never import kvt. Both files are byte-equal copies of the old
``tools/bcb_worker.py`` / ``tools/math_verify_worker.py``: their sha256 enters the environment lock hash, so keeping the
bytes keeps the plotted legacy keys (their docstrings still name the old modules for that reason)."""
