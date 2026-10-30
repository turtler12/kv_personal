"""Two-layer ``MlpResidual`` (``stage2.recon_mlp``): save / load round trip, apply vs a torch reference, depth-1
structure (and so every old digest) unchanged; old run keys unchanged with the new key-neutral field."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from kvt.maps.artifact import MlpResidual, SlotLayerMap, SlotMap

PAIR = "qwen3.5-4b__qwen3.8-27b"
REAL_HOT = os.environ.get("KVT_HOT", "")
RMLP16 = "5f1feb304075e19b"   # sup1k_s2_tok_rmlp16 before the key-neutral docs / es_row_frac fields


def _map(depth: int, seed: int = 0) -> SlotMap:
    g = torch.Generator().manual_seed(seed)
    d_in, h, d_out = 24, 16, 8
    mlp = MlpResidual(up=torch.randn(d_in, h, generator=g) * 0.3, b1=torch.randn(h, generator=g),
                      down=torch.randn(h, d_out, generator=g) * 0.3, activation="gelu_erf",
                      mid=torch.randn(h, h, generator=g) * 0.3 if depth == 2 else None,
                      b2=torch.randn(h, generator=g) if depth == 2 else None)
    lm = SlotLayerMap(target_layer=1, target_slot="k", inputs=((0, "k"), (1, "k"), (0, "tok")), heads=2,
                      W=torch.randn(d_in, d_out, generator=g), x_mean=None, y_mean=None, mlp=mlp)
    other = replace(lm, target_slot="v", inputs=((0, "v"), (1, "v"), (0, "tok")), mlp=None)
    return SlotMap(source={"id": "s"}, receiver={"id": "r"}, n_target_layers=2, layers=(lm, other), meta={})


def test_depth2_round_trip_and_apply(tmp_path: Path) -> None:
    m = _map(2)
    m.save(tmp_path / "m.safetensors")
    back = SlotMap.load(tmp_path / "m.safetensors")
    assert back.digest() == m.digest()
    lm = back.layer(1, "k")
    assert lm.mlp is not None and lm.mlp.depth == 2 and lm.structure()["mlp"]["depth"] == 2
    x = torch.randn(1, 5, 24, dtype=torch.float64)
    ref = x @ lm.W.double()
    mp = lm.mlp
    h = F.gelu(x @ mp.up.double() + mp.b1.double())
    h = F.gelu(h @ mp.mid.double() + mp.b2.double())  # type: ignore[union-attr]
    ref = ref + h @ mp.down.double()
    got = lm.apply(x.float(), dtype=torch.float32)
    torch.testing.assert_close(got.double(), ref, rtol=1e-5, atol=1e-5)
    # head_block slices only down; the hidden layers stay whole
    hb = lm.head_block(slice(1, 2))
    torch.testing.assert_close(hb.apply(x.float(), dtype=torch.float32), got[..., 4:])


def test_depth1_structure_unchanged() -> None:
    m = _map(1)
    st = m.layer(1, "k").structure()["mlp"]
    assert st == {"hidden": 16, "activation": "gelu_erf"}
    assert set(m.layer(1, "k").tensors()) == {"W", "mlp.up", "mlp.b1", "mlp.down"}
    assert m.layer(1, "k").mlp.depth == 1      # type: ignore[union-attr]


def test_mid_without_b2_refused() -> None:
    with pytest.raises(ValueError):
        MlpResidual(up=torch.zeros(3, 4), b1=torch.zeros(4), down=torch.zeros(4, 2), activation="gelu_erf",
                    mid=torch.zeros(4, 4))


def test_old_run_keys_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.fit import config_context, fit_inputs

    if not (REAL_HOT and (Path(REAL_HOT) / "data").is_dir()):
        pytest.skip("run keys need the stage-1/2 data pins on a real hot root (pod)")
    monkeypatch.setenv("KVT_HOT", REAL_HOT)
    want = {"sup1k_s2_tok": "bde6c40991a72115", "sup1k_s2_tok_aout16": "b55ef7cc8cb0a58b",
            "sup1k_s1_tok": "8c0caac26d6ecfb6", "sup1k_s2_tok_rmlp16": RMLP16}
    for name, key in want.items():
        assert fit_inputs(config_context((PAIR,), (name,)), PAIR, name).run_key == key, name
    new = fit_inputs(config_context((PAIR,), ("sup1k_s2_tok_rmlp16",)), PAIR, "sup1k_s2_tok_rmlp16")
    assert new.run_key == RMLP16 and list(want.values()).count(RMLP16) == 1
    assert new.method.stage2.recon_mlp is not None and new.method.stage2.recon_mlp.hidden == 4096
    gen = fit_inputs(config_context((PAIR,), ("sup1k_s2_tok_rmlp16g",)), PAIR, "sup1k_s2_tok_rmlp16g")
    assert gen.run_key not in (*want.values(), new.run_key)
    rm = gen.method.stage2.recon_mlp
    assert rm is not None and rm.docs == "stage1" and rm.es_row_frac == 0.25
    assert (rm.n_train_items, rm.n_es_items) == (200, 32)
    assert new.method.stage2.recon_mlp.docs == "bench" and new.method.stage2.recon_mlp.es_row_frac == 1.0
    lin = fit_inputs(config_context((PAIR,), ("sup1k_s2_tok_rlin16g",)), PAIR, "sup1k_s2_tok_rlin16g")
    assert lin.run_key not in (*want.values(), new.run_key, gen.run_key)
    assert lin.method.stage2.recon_mlp is not None and lin.method.stage2.recon_mlp.hidden == 0


def test_recon_docs_fields_key_neutral_at_default() -> None:
    from kvt.config.keys import canonical_json as canonical
    from kvt.config.schema import ConfigError, ReconMlpConfig

    s = canonical(ReconMlpConfig())
    assert "docs" not in s and "es_row_frac" not in s
    g = canonical(ReconMlpConfig(docs="stage1", es_row_frac=0.25))
    assert '"docs":"stage1"' in g and "es_row_frac" in g
    with pytest.raises(ConfigError):
        ReconMlpConfig(es_row_frac=0.0)


def test_slot_gain_key_neutral_and_new_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.config.keys import canonical_json as canonical
    from kvt.config.schema import ConfigError, SlotGainConfig
    from kvt.fit import config_context, fit_inputs

    with pytest.raises(ConfigError):
        SlotGainConfig(clip=(2.0, 1.0))
    with pytest.raises(ConfigError):
        SlotGainConfig(rule="rms_native")            # rms_native reads the select docs only
    with pytest.raises(ConfigError):
        SlotGainConfig(slot="kv")                    # centered_spread is per slot
    if not (REAL_HOT and (Path(REAL_HOT) / "data").is_dir()):
        pytest.skip("run keys need the stage-1/2 data pins on a real hot root (pod)")
    monkeypatch.setenv("KVT_HOT", REAL_HOT)
    want = {"sup1k_s2_tok": "bde6c40991a72115", "sup1k_s2_tok_aout16": "b55ef7cc8cb0a58b",
            "sup1k_s1_tok": "8c0caac26d6ecfb6", "sup1k_s2_tok_rmlp16": RMLP16,
            "sup1k_s2_tok_rmlp16g": "94d79659e7b4bb9b", "sup1k_s2_tok_rlin16g": "fa881dc32640683e"}
    for name, key in want.items():
        fi = fit_inputs(config_context((PAIR,), (name,)), PAIR, name)
        assert fi.run_key == key, name
        assert "slot_gain" not in canonical(fi.method)
    kcg = fit_inputs(config_context((PAIR,), ("sup1k_s2_tok_kcg16",)), PAIR, "sup1k_s2_tok_kcg16")
    assert kcg.run_key not in want.values()
    sg = kcg.method.stage2.slot_gain
    assert sg is not None and (sg.slot, sg.layers, sg.rule, tuple(sg.clip), sg.docs) == (
        "k", "attn", "centered_spread", (1.0, 4.0), "stage1")
    assert kcg.method.stage2.recon_mlp is None
    assert kcg.run_key == "e20cd37ce399931a"
    rn = fit_inputs(config_context((PAIR,), ("sup1k_s2_tok_rmlp16g_n",)), PAIR, "sup1k_s2_tok_rmlp16g_n")
    assert rn.run_key not in (*want.values(), kcg.run_key)
    sg = rn.method.stage2.slot_gain
    assert sg is not None and (sg.slot, sg.rule, sg.docs, sg.row_frac) == ("kv", "rms_native", "stage1_select", 1.0)
    assert rn.method.stage2.recon_mlp == fit_inputs(config_context((PAIR,), ("sup1k_s2_tok_rmlp16g",)), PAIR,
                                                    "sup1k_s2_tok_rmlp16g").method.stage2.recon_mlp
