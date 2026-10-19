"""``math500_think`` scorer plug-in (tools/gen_analyze.py imports ``kvt.gen_<bench>``): the MATH-500 scorer itself.

kvt/gen_math500.py reads the bench from the result header (settings.bench ``math500_think``: the math500 items with
thinking, 1018 GLM-5 pair) and scores the reply after </think> (kvt.reason.final_part) under the SAME scorer version;
an unfinished generation is wrong. ``python -m kvt.gen_math500_think score <files>`` == ``python -m kvt.gen_math500
score <files>``.
"""

from __future__ import annotations

from .gen_math500 import arm_scores, main, score_files  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(main())
