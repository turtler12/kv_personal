"""Shared helpers of the MlaDsaAdapter tests (agent B-mla): tiny fixtures, adapters (bf16 as loaded, or converted to
fp32 for exactness checks), a greedy continuous-batching driver over the decode state, and the near-tie comparison."""

from __future__ import annotations

import dataclasses
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from torch import Tensor, nn

from kvt.models.base import Placement
from kvt.models.mla_dsa import MlaDsaAdapter
from tests.fixtures.tiny_models import REL_TOL, TinyModel, build

CPU = Placement(devices=("cpu",))


def load(fx: TinyModel, *, fp32: bool = False, prefill_chunk: int | None = None, train: bool = False
         ) -> MlaDsaAdapter:
    """The adapter on CPU (bf16 as stored; ``fp32`` converts the loaded model for exactness checks)."""
    a = MlaDsaAdapter.load(fx.spec, CPU, train=train, prefill_chunk=prefill_chunk)
    if fp32:
        a.model.float()
    return a


def custom_fixture(base: TinyModel, root: Path, name: str, make: Callable[[], nn.Module]) -> TinyModel:
    """A tiny checkpoint of ``make()`` (seeded, bf16-representable) with ``base``'s tokenizer and spec fields."""
    path = root / name
    if not (path / "config.json").exists():
        torch.manual_seed(0)
        model = make().eval()
        with torch.no_grad():
            for p in model.parameters():
                p.copy_(p.to(torch.bfloat16).float())
        model.to(torch.bfloat16).save_pretrained(str(path))
        for f in base.path.iterdir():
            if f.name.startswith(("tokenizer", "special_tokens")):
                shutil.copy(f, path / f.name)
    cfg = model_config(path)
    geometry = {"layers": cfg.num_hidden_layers, "latent": cfg.kv_lora_rank, "rope_k": cfg.qk_rope_head_dim}
    if getattr(cfg, "indexer_types", None):
        geometry.update(index=cfg.index_head_dim, index_layers=sum(t == "full" for t in cfg.indexer_types))
    spec = dataclasses.replace(base.spec, name=f"tiny-{name}", hf_id=str(path), tokenizer_id=str(path),
                               geometry=geometry)
    return dataclasses.replace(base, path=path, spec=spec)


def model_config(path: Path):  # noqa: ANN201 - a transformers PretrainedConfig
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(str(path))


def tiny(name: str, root: Path) -> TinyModel:
    return build(name, root)


def greedy_decode(a: MlaDsaAdapter, prompts: Sequence[Sequence[int]], budgets: Sequence[int], *, slots: int = 2,
                  tail: int = 0) -> list[list[int]]:
    """Greedy continuous batching on ``a.new_decode_state`` (rows refilled as they end, as the old
    ``glm5.generate``): each job prefills its prompt natively (``tail`` > 0: all but the last ``tail`` tokens, then
    ``extend``), takes its first token from the last prompt logits and decodes until its budget."""
    queue = list(range(len(prompts)))
    cap = max(len(p) + b for p, b in zip(prompts, budgets, strict=True)) + 1
    ds = a.new_decode_state(slots, cap)
    rows: list[int | None] = [None] * slots
    out: dict[int, list[int]] = {}

    def place(s: int) -> None:
        rows[s] = None
        while queue:
            j = queue.pop(0)
            p = torch.tensor(prompts[j])
            with torch.no_grad():
                if tail:
                    pre = a.prefill(p[None, :-tail])
                    ds.insert(s, pre.cache, len(p) - tail)
                    logits = ds.extend(s, p[-tail:])
                else:
                    pre = a.prefill(p[None])
                    ds.insert(s, pre.cache, len(p))
                    logits = pre.logits[0, -1]
            out[j] = [int(logits.float().argmax())]
            if len(out[j]) < budgets[j]:
                rows[s] = j
                return
        ds.evict(s)

    for s in range(slots):
        place(s)
    while any(r is not None for r in rows):
        active = torch.tensor([r is not None for r in rows])
        ids = torch.tensor([out[r][-1] if r is not None else 0 for r in rows])
        logits = ds.step(ids, active)
        for s, r in enumerate(rows):
            if r is None:
                continue
            out[r].append(int(logits[s].argmax()))
            if len(out[r]) >= budgets[r]:
                place(s)
    return [out[j] for j in range(len(prompts))]


def assert_greedy(got: list[int], ref: list[int], ref_logits: Tensor | None, dtype: torch.dtype, what: str,
                  ref_prefix_ok: Callable[[int], bool] = lambda i: True) -> None:
    """Equal tokens, except that the sequences may part at a near-tie of the reference logits (then stop comparing).
    ``ref_prefix_ok(i)`` says whether ``ref_logits[i]`` belongs to the same prefix as ``ref``'s first i tokens."""
    assert len(got) == len(ref), what
    for i, (g, r) in enumerate(zip(got, ref, strict=True)):
        if g == r:
            continue
        assert ref_logits is not None and ref_prefix_ok(i), \
            f"{what}: step {i} chose {g}, reference {r} ({got} vs {ref})"
        row = ref_logits[i]
        margin = float(row[r] - row[g])
        assert margin <= REL_TOL[dtype] * float(row.abs().max()), \
            f"{what}: step {i} chose {g}, reference {r} leads by {margin:.4g} (got {got}, reference {ref})"
        return


def rel(got: Tensor, ref: Tensor) -> float:
    got, ref = got.detach().float().cpu(), ref.detach().float().cpu()
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-12))
