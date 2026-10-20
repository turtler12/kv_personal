"""Legacy maps -> SlotMap: the converted map applies like the OLD apply (golden outputs of ``~/kvt_ref`` on fixed
inputs), the legacy digest formulas reproduce the old digests, and the layout rules (per-head means, uncentered maps,
MLP residual, GLM slot rename + index bias) hold."""

from __future__ import annotations

import torch

from kvt.maps.artifact import SlotMap
from kvt.migrate import legacy as L
from kvt.migrate import maps as M
from tests.migrate.k_fixtures import (
    LEGACY,
    RCV_ID,
    SRC_ID,
    expect,
    glm_source_slots,
    gqa_source_slots,
    old_gqa_out,
    tensors,
)


def _convert(name: str) -> tuple[L.LegacyTransferMap, SlotMap]:
    leg = L.read_map(LEGACY / "mappers" / f"{name}.safetensors")
    assert isinstance(leg, L.LegacyTransferMap)
    sm = M.convert(leg, source=SRC_ID, receiver=RCV_ID, n_target_layers=4, widths={"k": 8, "v": 8}, meta={},
                   notes=[])
    return leg, sm


def test_legacy_digests_match_old_code() -> None:
    for name in ("rwlike", "kvlingo", "ridge", "glm5"):
        assert L.read_map(LEGACY / "mappers" / f"{name}.safetensors").digest() == expect()[f"digest.{name}"]


def test_transfer_maps_apply_like_the_old_code() -> None:
    for name in ("rwlike", "kvlingo", "ridge"):
        _, sm = _convert(name)
        for dt_name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            out = sm.apply(gqa_source_slots(dt), dtype=dt)
            for t in range(4):
                for slot in ("k", "v"):
                    old = old_gqa_out(name, dt_name, t, slot)
                    new = out[slot][t].float()
                    if dt == torch.float32:
                        torch.testing.assert_close(new, old, rtol=1e-5, atol=1e-6)
                    else:   # the same per-head einsum in bf16: equal up to bf16 noise
                        torch.testing.assert_close(new, old, rtol=2e-2, atol=2e-2)


def test_layout_rules() -> None:
    _, rw = _convert("rwlike")
    m = rw.layer(1, "k")
    assert m.x_mean is not None and m.x_mean.shape[0] == 2         # per-head means differ: G = heads
    assert m.inputs == ((1, "k"), (0, "k"))                         # stored source-layer order kept
    _, ridge = _convert("ridge")
    assert ridge.layer(0, "v").x_mean.shape[0] == 1                # equal means: G = 1
    leg, kv = _convert("kvlingo")
    k1 = kv.layer(1, "k")
    assert k1.x_mean is None and k1.y_mean is None and k1.mlp is not None
    old = leg.layers[1].key_heads
    assert torch.equal(k1.W, torch.cat([h.weights for h in old], dim=1))   # W byte-identical (fp32)


def test_legacy_apply_matches_golden() -> None:
    for name in ("rwlike", "kvlingo"):
        leg, _ = _convert(name)
        out = M.legacy_apply(leg, gqa_source_slots(), dtype=torch.float32)
        torch.testing.assert_close(out["k"][3], old_gqa_out(name, "fp32", 3, "k"), rtol=1e-5, atol=1e-6)


def test_glm5_map() -> None:
    leg = L.read_map(LEGACY / "mappers" / "glm5.safetensors")
    assert isinstance(leg, L.LegacyGlm5Map)
    sm = M.convert(leg, source=SRC_ID, receiver=RCV_ID, n_target_layers=4,
                   widths={"rope_k": 4, "latent": 6, "index": 3}, meta={}, notes=[])
    t = tensors()
    for dt_name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        out = sm.apply(glm_source_slots(dt), dtype=dt)
        for layer in range(4):
            for slot in ("rope_k", "latent", "index"):
                key = f"glm.out.{dt_name}.{layer}.{slot}"
                if key not in t:
                    assert slot == "index" and out.get("index", [None] * 4)[layer] is None
                    continue
                tol = {"rtol": 1e-6, "atol": 1e-6} if dt == torch.float32 else {"rtol": 0, "atol": 0}
                torch.testing.assert_close(out[slot][layer][0].float(), t[key], **tol)
    ix = sm.layer(3, "index")
    band = leg.source_layers[3]
    assert ix.inputs == tuple((s, "rope_k") for s in band) + tuple((s, "latent") for s in band)
    assert ix.y_mean is not None and ix.x_mean is None
    assert M.verify_apply(leg, sm).ok


def test_save_load_record_and_legacy_md(tmp_path) -> None:  # noqa: ANN001
    from kvt.config.load import load_pair

    leg, sm = _convert("rwlike")
    assert M.verify_apply(leg, sm).ok
    entry = load_pair("qwen3-1.7b__qwen3-8b").maps["sup1k"]
    rec = M.map_record(legacy_run_key="rc-8660e1807241", slotmap=sm, pair="qwen3-1.7b__qwen3-8b", map_name="sup1k",
                       entry=entry, answers_key="a" * 16, legacy=leg, legacy_path="mappers/x.safetensors",
                       selection=None, notes=["trained without <s>"])
    M.write_map(tmp_path, sm, rec)
    back = SlotMap.load(tmp_path / "map.safetensors")
    assert back.digest() == sm.digest() == rec["digest"]
    assert rec["source"] == SRC_ID and rec["migrated_from"]["legacy_digest"] == leg.digest()
    assert M.legacy_summary(leg)["metadata"]["gpu"] == "NVIDIA H200"
    md = (tmp_path / "LEGACY.md").read_text()
    assert "rc-8660e1807241" in md and "- trained without <s>" in md and "aaaaaaaaaaaaaaaa" in md


def test_geometry_mismatch_refused() -> None:
    leg = L.read_map(LEGACY / "mappers" / "ridge.safetensors")
    try:
        M.convert(leg, source=SRC_ID, receiver=RCV_ID, n_target_layers=4, widths={"k": 16}, meta={}, notes=[])
    except M.MapConversionError as e:
        assert "receiver slot width" in str(e)
    else:
        raise AssertionError("a width mismatch must be refused")
