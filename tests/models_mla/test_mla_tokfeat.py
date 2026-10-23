"""Token-identity features (``stage1.token_features = "embed_t_tm1"``, ``kvt.maps.tokfeat``) on a tiny GLM pair
(``glm4_moe_lite`` -> ``glm_moe_dsa``, tests/fixtures/tiny_models.py; lily-merge 2026-10-23: the GQA-only refusal lifted
for ``mla_dsa``). The checks of tests/stage1/test_token_features.py (tests/stage1/tokfeat_checks.py): the fit == the
explicit float64 design ``[band | E[id_t], E[id_t-1]]`` (moments, solve, held-out NRMSE), every application path
supplies the same features, ``TrainableMap`` at init == the base map. CPU, fp32-converted tiny checkpoints."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from kvt.stats.base import SHARED_LAYER
from tests.fixtures.tiny_models import TinyModel, build
from tests.models_mla.mla_helpers import load
from tests.stage1 import tokfeat_checks as tc
from tests.stage1.stage1_helpers import docset


@pytest.fixture(autouse=True)
def _roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    yield


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory: pytest.TempPathFactory) -> dict[str, TinyModel]:
    root = tmp_path_factory.mktemp("tiny_mla_tokfeat")
    return {n: build(n, root) for n in ("glm4_moe_lite", "glm_moe_dsa")}


def _pair(fx: dict[str, TinyModel]):  # noqa: ANN202
    return load(fx["glm4_moe_lite"], fp32=True), load(fx["glm_moe_dsa"], fp32=True)


def test_token_block_joins_every_group(fixtures: dict[str, TinyModel], tmp_path: Path) -> None:
    src, tgt = _pair(fixtures)
    ctx = tc.tok_context(src, tgt, docset(4, 2, vocab=97), tmp_path)
    hidden = int(tc.emb_of(src).shape[1])
    assert ctx.groups and all(g.name.endswith("+tok") and g.shared == ("tok",) and g.shared_widths == (2 * hidden,)
                              for g in ctx.groups)


def test_fit_equals_explicit_ridge_on_band_and_token_features(fixtures: dict[str, TinyModel], tmp_path: Path) -> None:
    src, tgt = _pair(fixtures)
    docs = docset(6, 2, lengths=(96, 90, 100), vocab=97)
    m = tc.check_fit(src, tgt, docs, tmp_path, nu=1)
    assert all(lm.inputs[-1] == (SHARED_LAYER, "tok") for lm in m.layers)


def test_application_paths_supply_the_same_features(fixtures: dict[str, TinyModel], tmp_path: Path) -> None:
    src, tgt = _pair(fixtures)
    docs = docset(4, 2, vocab=97)
    _ctx, m, _rec = tc.fit(src, tgt, docs, tmp_path, nu=1)
    plain = load(fixtures["glm4_moe_lite"], fp32=True)
    targets = tuple(dict.fromkeys(lm.target_slot for lm in m.layers))
    tc.check_paths(src, tgt, docs, m, plain_src=plain, trainable_slots=targets)
