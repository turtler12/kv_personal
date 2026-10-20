"""Legacy GLM moments -> the new stats layout: a permutation / split of the old joint group (critic #18). Re-solving
the relative-depth base from the converted moments with the NEW solver reproduces the OLD ``glm5_map.solve_base``
maps (both index-intercept variants) written by the old code."""

from __future__ import annotations

import torch

from kvt.migrate import legacy as L
from kvt.migrate import stats as S
from kvt.models.base import CacheSpec, Slot, routing
from kvt.stats.moments import load_moments
from tests.migrate.k_fixtures import LEGACY, expect, tensors

MOMENTS = LEGACY / "resume" / "glm4.7-flash-to-glm5.3" / "glm5_moments-0123456789abcdef"
SRC = CacheSpec(n_layers=3, slots=(Slot("rope_k", 4, 1, None, (0, 1, 2)), Slot("latent", 6, 1, None, (0, 1, 2))))
TGT = CacheSpec(n_layers=4, slots=(Slot("rope_k", 4, 1, None, (0, 1, 2, 3)), Slot("latent", 6, 1, None, (0, 1, 2, 3)),
                                   Slot("index", 3, 1, None, (1, 3), trainable=False)))


def _converted():
    tens, entry = L.read_glm_moments(MOMENTS)
    route = routing("mla_dsa", "mla_dsa", SRC, TGT)
    m, groups = S.convert(tens, entry, route=route, src_cache=SRC, tgt_cache=TGT, docs_sha="d" * 16, stride=1)
    return m, groups, route, entry


def test_resolve_reproduces_old_solve_base() -> None:
    from kvt.methods.ridge import fit_layers, relative_depth_band, ridge_from_moments

    m, groups, route, _ = _converted()
    t = tensors()
    for icpt in (False, True):
        layers = fit_layers(m, route, groups, TGT, lambda tl: relative_depth_band(tl, 3, 4, 2), ridge_from_moments,
                            lambda s, icpt=icpt: {"lam": 0.01, "center": False, "intercept": icpt and s == "index",
                                                  "solve_dtype": "float32"})
        by = {(x.target_layer, x.target_slot): x for x in layers}
        for tl in range(4):
            band = tuple(relative_depth_band(tl, 3, 4, 2))
            assert list(band) == expect()[f"moments.bands.{icpt}"][tl]
            for slot, kind in (("rope_k", "key"), ("latent", "value"), ("index", "index")):
                key = f"solve.{icpt}.{tl}.{kind}"
                if key not in t:
                    assert (tl, slot) not in by
                    continue
                torch.testing.assert_close(by[(tl, slot)].W, t[key], rtol=1e-4, atol=1e-5)
                if icpt and slot == "index":
                    torch.testing.assert_close(by[(tl, slot)].y_mean, t[f"solve.True.{tl}.index_bias"], rtol=1e-4,
                                               atol=1e-5)


def test_geometry_checked_and_written(tmp_path) -> None:  # noqa: ANN001
    m, groups, _route, entry = _converted()
    gm = m.groups["rope_k+latent"]
    assert gm.n == int(entry["n"]) and set(gm.C) == {"rope_k", "latent", "index"} and gm.yy_block is None
    bad = CacheSpec(n_layers=4, slots=TGT.slots[:2])
    try:
        S.check_geometry(entry, groups[0], bad)
    except S.StatsMigrationError:
        pass
    else:
        raise AssertionError("a target layout without the index slot must be refused")

    import json

    from kvt.config.load import load_globals, load_model
    from kvt.stats.moments import moments_key

    kw = {"source": load_model("glm4.7-flash"), "receiver": load_model("glm5.3"), "context_len": 40,
          "slot_schemes": {"source": "mla-dsa-fp32strip-v1", "receiver": "mla-dsa-fp32strip-v1"},
          "rules": load_globals()}
    S.write(tmp_path, m, tgt_cache=TGT, legacy_path="x", legacy_entry=entry, **kw)
    back = load_moments(tmp_path / "moments.safetensors")
    g2 = back.groups["rope_k+latent"]
    assert torch.equal(g2.G, gm.G) and torch.equal(g2.C["index"], gm.C["index"])
    record = json.loads((tmp_path / "record.json").read_text())
    assert record["stats_key"] == moments_key(m, **kw) and record["migrated_from"]["path"] == "x"
