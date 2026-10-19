"""``qmsum_think`` scorer plug-in (tools/gen_analyze.py imports ``kvt.gen_<bench>``): the QMSum key-fact scores of
the qmsum items generated WITH thinking (1018 GLM-5 pair; judged by ``tools/qmsum_score.py --bench qmsum_think judge``
against the eval's frozen key facts, on the reply after </think>)."""

from __future__ import annotations

from pathlib import Path

from .gen_qmsum import arm_scores as _arm_scores


def arm_scores(first: Path, retry: Path | None = None, ids: list[str] | None = None) -> dict[str, dict]:
    return _arm_scores(first, retry, ids=ids, bench="qmsum_think")
