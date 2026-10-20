"""The k rule (DECISIONS #36, ``GlobalsConfig.fit.k_rule = "lowest_nll"``, ``k_tie = "smaller"``): every candidate is
already fitted; on the held-out select docs each candidate's mean boundary NLL is measured
(:func:`kvt.methods.nrmse.heldout_pass` with ``nll=True``: map the source's cache of [0, L-2), the receiver decodes
token L-2, NLL of token L-1). The lowest mean NLL wins, ties -> smaller k. A candidate with a non-finite doc NLL is
invalid. The same pass records every candidate's held-out NRMSE (diagnostic only, never a selection criterion).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from kvt.maps.artifact import SlotMap
from kvt.methods.base import Record, Stage1Context
from kvt.methods.nrmse import heldout_pass

SELECTION_RULE = "lowest mean held-out boundary NLL, then smaller k"


@dataclass(frozen=True)
class CandidateScore:
    """One candidate's held-out result (``mean_nll`` None when invalid)."""

    k: int
    digest: str
    invalid_reason: str | None
    mean_nll: float | None
    nrmse: Mapping[str, float]

    @property
    def valid(self) -> bool:
        return self.invalid_reason is None


def decide(scores: Sequence[CandidateScore]) -> int:
    """The k rule: lowest mean NLL over the valid candidates, ties -> smaller k."""
    valid = [s for s in scores if s.valid]
    if not valid:
        raise RuntimeError("no valid k candidate")
    return min(valid, key=lambda s: (s.mean_nll, s.k)).k  # type: ignore[operator]


def select(candidates: Mapping[int, SlotMap], ctx: Stage1Context) -> tuple[int, Record]:
    """(chosen k, record with every candidate's k, digest, mean NLL, NRMSE, validity and the decision)."""
    if not candidates:
        raise ValueError("select_k needs at least one candidate")
    docs = ctx.docs()
    if not docs.select:
        raise ValueError("select_k needs held-out select docs (DocSetConfig.n_select >= 1)")
    ks = sorted(candidates)
    got = heldout_pass({str(k): candidates[k] for k in ks}, ctx, tag="candidates", nll=True)
    scores = [CandidateScore(k=k, digest=candidates[k].digest(), invalid_reason=got[str(k)].invalid,
                             mean_nll=(sum(got[str(k)].nlls) / len(got[str(k)].nlls)
                                       if got[str(k)].invalid is None else None),
                             nrmse=got[str(k)].nrmse()) for k in ks]
    for s in scores:
        ctx.log(f"select_k k={s.k}: NLL={s.mean_nll} NRMSE={s.nrmse['pooled']:.4f} valid={s.valid}")
    chosen = decide(scores)
    ctx.log(f"select_k: SELECTED k={chosen} ({SELECTION_RULE})")
    return chosen, {
        "rule": SELECTION_RULE, "selection_docs": len(docs.select), "docs_sha": docs.sha,
        "candidates": [{"k": s.k, "digest": s.digest, "valid": s.valid, "invalid_reason": s.invalid_reason,
                        "mean_selection_nll": s.mean_nll, "nrmse": dict(s.nrmse)} for s in scores],
        "selected_k": chosen, "selected_digest": candidates[chosen].digest()}
