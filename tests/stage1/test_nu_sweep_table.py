"""The nu-sweep table (``kvt.fit``): paired SE vs the best nu, the share of the context gain recovered, the
pre-registered pick rule, and the receiver's own boundary baselines (tiny qwen3, CPU)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from kvt.fit import PICK_RULE, boundary_baselines, sweep_stats, sweep_table


def _row(nu: int, nlls: list[float] | None) -> dict[str, object]:
    return {"nu": nu, "heldout_nll": None if nlls is None else sum(nlls) / len(nlls), "nlls": nlls, "nrmse": 0.5,
            "map_params": nu * 10**8, "gflop_per_token": 0.2 * nu, "solve_s": 1.0}


def test_pick_rule_and_columns() -> None:
    rows = [_row(2, [3.0, 3.2, 3.1]), _row(8, [2.0, 2.4, 2.1]), _row(16, [2.01, 2.38, 2.12]), _row(32, None)]
    pick = sweep_stats(rows, native=[1.0, 1.0, 1.0], nocontext=[4.0, 4.0, 4.0])
    best = rows[1]
    assert rows[1]["se_vs_best"] == 0.0 and math.isclose(rows[1]["gain_recovered"], (4.0 - best["heldout_nll"]) / 3)
    d = [0.01, -0.02, 0.02]
    m = sum(d) / 3
    assert math.isclose(rows[2]["se_vs_best"], math.sqrt(sum((x - m) ** 2 for x in d) / 2 / 3))
    assert pick == 8                       # nu 2 is far worse; nu 8 is the best and the smallest within 1 SE
    assert "se_vs_best" not in rows[3]
    text = "\n".join(sweep_table(rows, [1.0] * 3, [4.0] * 3, pick))
    assert PICK_RULE in text and "-> nu 8" in text and "| 32 | invalid |" in text
    rows = [_row(4, [2.05, 2.30, 2.15]), _row(8, [2.0, 2.4, 2.1])]
    assert sweep_stats(rows, [1.0] * 3, [4.0] * 3) == 4    # within 1 SE of the best: the smaller nu wins
    assert sweep_stats([_row(4, None)], [1.0], [4.0]) is None


def test_boundary_baselines(tmp_path) -> None:  # noqa: ANN001
    from kvt.models.base import Placement
    from kvt.models.gqa import GqaAdapter
    from tests.fixtures.tiny_models import build

    fx = build("qwen3", tmp_path)
    a = GqaAdapter.load(fx.spec, Placement(devices=("cpu",)))
    docs = [SimpleNamespace(ids=tuple(fx.ids(n, n).tolist())) for n in (12, 20)]
    native, nocontext = boundary_baselines(a, docs, fx.spec)
    for d, nat, noc in zip(docs, native, nocontext, strict=True):
        ids = torch.tensor([list(d.ids)])
        with torch.no_grad():
            lg = a.prefill(ids[:, :-1], logits_to_keep=1).logits[:, -1].float()
            want = float(F.cross_entropy(lg, ids[0, -1:]))
            lg = a.prefill(ids[:, -2:-1], logits_to_keep=1).logits[:, -1].float()   # qwen3: no seq_prefix
            want_noc = float(F.cross_entropy(lg, ids[0, -1:]))
        assert math.isclose(nat, want, rel_tol=1e-5) and math.isclose(noc, want_noc, rel_tol=1e-5)
