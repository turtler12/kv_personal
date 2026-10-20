"""The migrated GLM map loads and evaluates in the new code (SPEC section 10): a legacy ``glm5-mla-v1`` map over the
tiny GLM-4.7-Flash -> GLM-5.3 fixtures is converted, saved under ``maps/legacy``, loaded back and run end to end by
``kvt.maps.bridge.mapped_prefix`` on the real ``MlaDsaAdapter``s; the receiver's logits on the mapped prefix equal those
on the cache the OLD map arithmetic gives (bf16 noise)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from kvt import paths
from kvt.maps.artifact import SlotMap
from kvt.maps.bridge import mapped_prefix, source_slots
from kvt.migrate import legacy as L
from kvt.migrate import maps as M
from kvt.models.base import Placement
from kvt.models.mla_dsa import MlaDsaAdapter
from tests.fixtures.tiny_models import build

CPU = Placement(devices=("cpu",))


@pytest.fixture(scope="module")
def adapters(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    root = tmp_path_factory.mktemp("tiny")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(root / "hot"))
        mp.setenv("KVT_DURABLE", str(root / "durable"))
        yield _load(root)


def _load(root: Path) -> tuple[MlaDsaAdapter, MlaDsaAdapter]:
    src = MlaDsaAdapter.load(build("glm4_moe_lite", root).spec, CPU)
    rcv = MlaDsaAdapter.load(build("glm_moe_dsa", root).spec, CPU)
    return src, rcv  # type: ignore[return-value]


def _legacy_glm_map(path: Path, src: MlaDsaAdapter, rcv: MlaDsaAdapter) -> None:
    """A map in the old ``glm5_map`` layout: per target layer a band of 2 source layers, key / value / index (+ bias)."""
    g = torch.Generator().manual_seed(0)
    w = {s.name: s.width for s in rcv.cache.slots}
    index_layers = set(rcv.cache.slot("index").layers)
    n_src = src.cache.n_layers
    bands = [[min(t, n_src - 2), min(t, n_src - 2) + 1] for t in range(rcv.cache.n_layers)]
    tensors = {}
    for t, band in enumerate(bands):
        tensors[f"{t}.key"] = 0.1 * torch.randn(len(band) * w["rope_k"], w["rope_k"], generator=g)
        tensors[f"{t}.value"] = 0.1 * torch.randn(len(band) * w["latent"], w["latent"], generator=g)
        if t in index_layers:
            tensors[f"{t}.index"] = 0.1 * torch.randn(len(band) * (w["rope_k"] + w["latent"]), w["index"], generator=g)
            tensors[f"{t}.index_bias"] = 0.1 * torch.randn(w["index"], generator=g)
    save_file(tensors, str(path), {"glm5_map": L.GLM5_FORMAT, "source_model_id": "src", "source_revision": "a",
                                   "target_model_id": "rcv", "target_revision": "b",
                                   "source_layers": json.dumps(bands), "metadata": json.dumps({"gpu": "test"})})


def test_glm_map_loads_and_evaluates(adapters: tuple[MlaDsaAdapter, MlaDsaAdapter], tmp_path: Path) -> None:
    src, rcv = adapters
    _legacy_glm_map(tmp_path / "glm5.safetensors", src, rcv)
    leg = L.read_map(tmp_path / "glm5.safetensors")
    assert isinstance(leg, L.LegacyGlm5Map)
    sm = M.convert(leg, source=src.spec.identity(), receiver=rcv.spec.identity(), n_target_layers=rcv.cache.n_layers,
                   widths={s.name: s.width for s in rcv.cache.slots}, meta={}, notes=[])
    assert M.verify_apply(leg, sm).ok
    out = tmp_path / paths.legacy_map_rel("glm4.7-flash__glm5.3", "rc-0d2800dd76de")
    sm.save(out / "map.safetensors")
    back = SlotMap.load(out / "map.safetensors")
    assert back.digest() == sm.digest()

    ids = torch.randint(16, 97, (1, 12), generator=torch.Generator().manual_seed(1))
    q = torch.randint(16, 97, (1, 4), generator=torch.Generator().manual_seed(2))
    with torch.inference_mode():
        new = rcv.prefill(q, cache=mapped_prefix(src, rcv, back, ids, map_dtype=torch.bfloat16), logits_to_keep=4)
        old_slots = M.legacy_apply(leg, source_slots(src, ids), dtype=torch.bfloat16)
        old_cache = rcv.from_slots(old_slots, positions=torch.arange(12), dtype=rcv.dtype, frozen=False)
        old = rcv.prefill(q, cache=old_cache, logits_to_keep=4)
    assert torch.isfinite(new.logits).all()
    torch.testing.assert_close(new.logits.float(), old.logits.float(), rtol=2e-2, atol=2e-2)
