"""Optional local-vs-OpenRouter parity report (~20 rows; ``BackendsConfig.parity_n``). Report only: it never blocks a
pipeline and never changes a key.

For the same prompts it compares the two backends' turns under the LOCAL model: the mean per-token NLL of the
OpenRouter turn teacher-forced through the local model vs the same for the local samples (a provider whose kernels,
template or sampling differ shows up as a higher NLL of its text), plus the prompt-token agreement (the provider's
``prompt_tokens`` vs ``len(prompt_ids)``; critic #23 records rather than asserts it) and the finish / length mix.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from kvt.gen.base import GenResult
from kvt.models.base import ModelAdapter
from kvt.store.atomic import write_json_atomic

__all__ = ["parity_report", "turn_nll"]


def turn_nll(adapter: ModelAdapter, prompt_ids: Sequence[int], turn_ids: Sequence[int]) -> float:
    """Mean NLL (nats / token, fp32) of ``turn_ids`` after ``prompt_ids`` under ``adapter`` (one teacher-forced
    pass)."""
    if not turn_ids:
        raise ValueError("an empty turn has no NLL")
    ids = torch.tensor([list(prompt_ids) + list(turn_ids)], dtype=torch.long, device=adapter.input_device)
    with torch.no_grad():
        out = adapter.prefill(ids, logits_to_keep=len(turn_ids) + 1)
    logp = torch.log_softmax(out.logits[0, :-1].float(), dim=-1)
    tgt = torch.tensor(list(turn_ids), dtype=torch.long, device=logp.device)
    return float(-logp.gather(-1, tgt[:, None]).mean())


def _side(adapter: ModelAdapter, rows: Sequence[GenResult], prompts: Mapping[str, Sequence[int]]) -> dict[str, object]:
    nll = [turn_nll(adapter, prompts[r.row_id], r.ids) for r in rows if r.ids]
    return {"n": len(rows), "nll_mean": statistics.fmean(nll) if nll else None,
            "finish": {f: sum(r.finish == f for r in rows) for f in ("stop", "length", "error")},
            "gen_tokens_mean": statistics.fmean(len(r.ids) for r in rows) if rows else None}


def parity_report(adapter: ModelAdapter, *, local: Sequence[GenResult], remote: Sequence[GenResult],
                  prompts: Mapping[str, Sequence[int]], out: Path) -> Mapping[str, object]:
    """The parity report of ``remote`` (OpenRouter) vs ``local`` rows of the same prompts (``prompts``: row id ->
    prompt ids), written atomically to ``out`` (JSON) and returned."""
    ok = [r for r in remote if r.finish != "error"]
    agree = [r.prompt_tokens == r.prompt_tokens_local for r in ok if r.prompt_tokens]
    report: dict[str, object] = {
        "format": "kvt-parity-v1", "model": adapter.spec.name,
        "local": _side(adapter, [r for r in local if r.finish != "error"], prompts),
        "remote": _side(adapter, ok, prompts),
        "served": sorted({f"{r.served.get('slug')}@{r.served.get('provider')}" for r in ok}),
        "prompt_tokens_equal": sum(agree), "prompt_tokens_compared": len(agree),
        "prompt_tokens_abs_diff_mean": (statistics.fmean(abs(r.prompt_tokens - r.prompt_tokens_local) for r in ok
                                                          if r.prompt_tokens) if agree else None)}
    lo, re = report["local"]["nll_mean"], report["remote"]["nll_mean"]   # type: ignore[index]
    report["nll_gap"] = None if lo is None or re is None else re - lo
    write_json_atomic(Path(out), report)
    return report
