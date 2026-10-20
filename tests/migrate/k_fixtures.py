"""Shared fixtures of the migration tests: the legacy tree written by the OLD writers (``tests/golden/K-migrate``,
``make_legacy.py``), its expected values, and identities for the converted artifacts."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import torch

from kvt.store.atomic import load_safetensors

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "K-migrate"
LEGACY = GOLDEN / "legacy"
SRC_ID = {"hf_id": "src", "revision": "a" * 40}
RCV_ID = {"hf_id": "rcv", "revision": "b" * 40}


@cache
def expect() -> dict:
    return json.loads((GOLDEN / "expect.json").read_text())


@cache
def tensors() -> dict[str, torch.Tensor]:
    return load_safetensors(GOLDEN / "expect.safetensors")[0]


def gqa_source_slots(dtype: torch.dtype = torch.float32) -> dict[str, list[torch.Tensor]]:
    """The old fixture caches [1, H, T, D] as RoPE-free GQA slots [1, T, H*D] (head-major, old ``_flatten_heads``)."""
    t = tensors()
    out: dict[str, list[torch.Tensor]] = {"k": [], "v": []}
    for i in range(3):
        for s in ("k", "v"):
            x = t[f"in.{s}.{i}"]
            out[s].append(x.permute(0, 2, 1, 3).reshape(1, x.shape[2], -1).to(dtype))
    return out


def old_gqa_out(name: str, dt: str, layer: int, slot: str) -> torch.Tensor:
    """The old apply output [1, H, T, hd] as [1, T, H*hd]."""
    x = tensors()[f"out.{name}.{dt}.{layer}.{slot}"]
    return x.permute(0, 2, 1, 3).reshape(1, x.shape[2], -1)


def glm_source_slots(dtype: torch.dtype = torch.float32) -> dict[str, list[torch.Tensor]]:
    t = tensors()
    return {s: [t[f"glm.in.{s}.{i}"][None].to(dtype) for i in range(3)] for s in ("rope_k", "latent")}


def prompt_set(rows: list[dict] | None = None):  # noqa: ANN201 - kvt.data.base.PromptSet
    """The fixture's prompt rows as ``kvt.data.prompts.assemble`` builds them (template ``{context}\\n\\n{instruction}``:
    the joiner ends the mapped piece; the old builder joined ``context + "\\n\\n" + instruction`` the same way)."""
    from kvt.data.base import PromptRow, PromptSet
    from kvt.data.prompts import prompt_sha

    prs = tuple(PromptRow(**{**r, "context": r["context"] + ("\n\n" if r["instruction"] else "")})
                for r in (rows or expect()["policy"]["rows"]))
    return PromptSet(name="generic-selfstudy-v1", sha=prompt_sha(prs), rows=prs)
