"""``deveval_think`` scorer plug-in (tools/gen_analyze.py imports ``kvt.gen_<bench>``): the DevEval scorer itself.

kvt/gen_deveval.py detects a thinking-on result file from its header (settings.bench ``deveval_think``) and scores the
code after </think> only, under the SAME scorer version ($KVT_DEVEVAL_SCORER_VERSION). ``python -m kvt.gen_deveval_think
score <files>`` == ``python -m kvt.gen_deveval score <files>``.
"""

from __future__ import annotations

import os
import sys

from .gen_deveval import arm_counts, arm_scores, main, score_files  # noqa: F401

if __name__ == "__main__":  # as kvt.gen_deveval's own entry point (flush, then exit without waiting on threads)
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
