"""``bcb_think`` scorer plug-in (tools/gen_analyze.py imports ``kvt.gen_<bench>``): the BigCodeBench scorer itself.

kvt/gen_bcb.py detects a thinking-on result file from its header (settings.bench ``bcb_think``) and scores the reply
after </think> only, under the SAME scorer key (SCORER_VERSION + env hash). ``python -m kvt.gen_bcb_think score
<files>`` == ``python -m kvt.gen_bcb score <files>``.
"""

from __future__ import annotations

from .gen_bcb import arm_scores, main, score_files  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(main())
