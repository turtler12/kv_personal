"""Round 1 gen-eval: choice scoring runs every option of an item as one batched forward over copies of the boundary
prefix (the option tokens are known, so nothing is decoded token by token). Same mean NLLs, option mass and
prediction as the old per-token decode-state loop, up to float precision.

fp32 tiny families (GQA and MLA): option_nll items with options of different lengths (1..6 tokens), a letters item
(single-token options: mass), a prompt tail of several tokens after the prefix, and option batches smaller than the
option count. Goldens: ``tests/golden/gen-eval_r1/choice_<family>.pt``, written by running this file as a script
before the change."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from kvt.evals.choice import option_scores
from kvt.evals.protocol import Prompt
from kvt.models import registry
from kvt.models.gqa import GqaAdapter, load_text_model
from tests.fixtures.tiny_models import build
from tests.models_gqa.conftest import CPU

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "gen-eval_r1"
FAMILIES = ("qwen3", "glm4_moe_lite")
CASES = {   # name: (context tokens, tail tokens, option lengths)
    "short": (20, 1, (3, 1, 6, 2)),
    "tail": (40, 7, (4, 4, 5)),
    "letters": (30, 5, (1, 1, 1, 1)),
}


def _fp32(fx):  # noqa: ANN001, ANN202
    if fx.spec.adapter == "gqa":
        model, dmap = load_text_model(fx.spec, CPU, dtype=torch.float32)
        return GqaAdapter.from_model(fx.spec, model, dmap, CPU)
    a = registry.adapter_class(fx.spec.adapter).load(fx.spec, CPU)
    a.model.float()
    return a


def scenario(fx, a, option_batch: int | None) -> dict[str, torch.Tensor]:  # noqa: ANN001
    out = {}
    for i, (name, (ctx, tail, lens)) in enumerate(CASES.items()):
        ids = fx.ids(ctx + tail, 10 + i).tolist()
        opts = tuple(tuple(fx.ids(n, 50 + 7 * i + j).tolist()) for j, n in enumerate(lens))
        prompt = Prompt(ids=tuple(ids), context_len=ctx, options=opts)
        with torch.inference_mode():
            cache = a.prefill(torch.tensor([ids[:ctx]])).cache
        nll, mass = option_scores(a, cache, prompt, option_batch=option_batch)
        out[f"{name}_nll"] = torch.tensor(nll, dtype=torch.float64)
        out[f"{name}_mass"] = torch.tensor(float("nan") if mass is None else mass, dtype=torch.float64)
    return out


@pytest.mark.parametrize("option_batch", [None, 2])
@pytest.mark.parametrize("family", FAMILIES)
def test_batched_option_scores_match_old_loop(family: str, option_batch: int | None, tmp_path: Path) -> None:
    fx = build(family, tmp_path)
    got = scenario(fx, _fp32(fx), option_batch)
    old = torch.load(GOLDEN / f"choice_{family}.pt")
    assert set(got) == set(old)
    for k, v in got.items():
        assert torch.allclose(v, old[k], rtol=1e-5, atol=1e-6, equal_nan=True), (k, v, old[k])
        if k.endswith("_nll"):
            assert int(v.argmin()) == int(old[k].argmin()), k


if __name__ == "__main__":   # write the goldens with the code BEFORE the change
    import tempfile

    GOLDEN.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        for fam in FAMILIES:
            fx = build(fam, Path(d))
            torch.save(scenario(fx, _fp32(fx), None), GOLDEN / f"choice_{fam}.pt")
    sys.exit(0)
