"""Round 1 gen-eval: the decode state's length-aware attention (flex decoding over each slot's live KV blocks in
``step``, SDPA over the live columns in ``extend``) gives the same logits as the old masked fp32 kernel over every
column, up to float precision.

fp32 tiny GQA families (half-split and interleaved RoPE), three slots whose lengths straddle the 128-column flex
blocks, a long prompt tail (``extend``), refills, an idle slot and a finished slot. Checked against (1) a full HF
forward of each slot's sequence and (2) the logits the old kernel produced on the same scenario
(``tests/golden/gen-eval_r1/decode_<family>.pt``, written by running this file as a script before the change)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from kvt.models.gqa import GqaAdapter, load_text_model
from tests.fixtures.tiny_models import build
from tests.models_gqa.conftest import CPU, rel

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "gen-eval_r1"
FAMILIES = ("qwen3", "ernie4_5")
FP32 = 1e-5
PROMPTS = {0: (150, 1, 31), 1: (60, 2, 1), 2: (205, 3, 9)}   # slot: (prompt length, seed, tail run by extend)
CAPACITY = 230


def _fp32(spec) -> GqaAdapter:  # noqa: ANN001
    model, dmap = load_text_model(spec, CPU, dtype=torch.float32)
    return GqaAdapter.from_model(spec, model, dmap, CPU)


def scenario(fx, a: GqaAdapter) -> dict[str, torch.Tensor]:  # noqa: ANN001
    """Logits of every extend and every active step (fixed feed tokens, so both paths see the same sequences)."""
    ds = a.new_decode_state(3, CAPACITY)
    out: dict[str, torch.Tensor] = {}
    seqs: dict[int, torch.Tensor] = {}

    def start(slot: int) -> None:
        n, seed, tail = PROMPTS[slot]
        p = fx.ids(n, seed)
        ds.insert(slot, a.prefill(p[None, :-tail]).cache, n - tail)
        out[f"extend{slot}"] = ds.extend(slot, p[-tail:])
        seqs[slot] = p

    start(0)
    start(2)
    feed = fx.ids(8, 99)
    for t in range(8):
        if t == 3:
            start(1)
        active = torch.tensor([s in seqs and (s != 2 or t < 5) for s in range(3)])
        ids = torch.tensor([int(feed[(t + s) % 8]) for s in range(3)])
        logits = ds.step(ids, active)
        for s in range(3):
            if active[s]:
                out[f"step{t}_{s}"] = logits[s]
                seqs[s] = torch.cat([seqs[s], ids[s:s + 1]])
    out.update({f"seq{s}": q for s, q in seqs.items()})
    return out


@pytest.mark.parametrize("family", FAMILIES)
def test_decode_state_logits_match_old_kernel_and_full_forward(family: str, tmp_path: Path) -> None:
    fx = build(family, tmp_path)
    got = scenario(fx, _fp32(fx.spec))
    old = torch.load(GOLDEN / f"decode_{family}.pt")
    assert set(got) == set(old)
    for k, v in got.items():
        if k.startswith("seq"):
            assert torch.equal(v, old[k]), k
        else:
            assert rel(v, old[k]) <= FP32, k
    ref = fx.reference(torch.float32)
    with torch.no_grad():
        for s in range(3):
            full = ref(input_ids=got[f"seq{s}"][None]).logits[0]
            n = PROMPTS[s][0]
            assert rel(got[f"extend{s}"], full[n - 1]) <= FP32
            steps = sorted((int(k[4:].split("_")[0]), v) for k, v in got.items() if k.startswith("step") and
                           k.endswith(f"_{s}"))
            for j, (_t, v) in enumerate(steps):
                assert rel(v, full[n + j]) <= FP32, f"slot {s} step {j}"


if __name__ == "__main__":   # write the goldens with the code BEFORE the change
    import tempfile

    GOLDEN.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        for fam in FAMILIES:
            fx = build(fam, Path(d))
            torch.save(scenario(fx, _fp32(fx.spec)), GOLDEN / f"decode_{fam}.pt")
    sys.exit(0)
