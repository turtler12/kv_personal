"""A plain recipe's stage-1 moments read off a token-feature recipe's moments of the same docs
(``kvt.stats.moments.drop_shared``, ``kvt.fit.moments_files``): the token run's groups are the plain groups with the
shared token block appended LAST, so the plain moments are the leading rows / columns of its ``G`` / ``xs`` / ``C`` and
its target sums. On the CPU the sliced moments, and so the plain reldepth map, are BITWISE a real plain pass's; also
through the stats file read from a private mapping (``kvt.store.atomic.map_bytes``)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from stage1_helpers import SPEED, context, docset, groups_of
from test_token_features import DOCS, KIND, LONG, tok_pair

from kvt.config.schema import ReldepthRidgeConfig
from kvt.maps import tokfeat
from kvt.methods.base import stage1_plugin
from kvt.stats.capture import capture_moments
from kvt.stats.moments import drop_shared, load_moments, moment_tensors, save_moments
from kvt.store import atomic
from kvt.store.checkpoint import Checkpoint


def _moments(src, tgt, docs, groups, root: Path):  # noqa: ANN001, ANN202
    route, _ = groups_of(src, tgt)
    return capture_moments(src, tgt, docs, route, groups, stride=DOCS.stride, target_cov=False,
                           ckpt=Checkpoint("m", {"t": 1}, root=root), speed=SPEED, log=lambda s: None)


def _bitwise(a, b) -> None:  # noqa: ANN001
    ta, tb = moment_tensors(a.groups), moment_tensors(b.groups)
    assert set(ta) == set(tb)
    for k in ta:
        assert ta[k].shape == tb[k].shape and torch.equal(ta[k], tb[k]), k
    assert (a.n_docs, a.docs_sha, a.stride, a.target_cov) == (b.n_docs, b.docs_sha, b.stride, b.target_cov)
    assert [g.n for g in a.groups.values()] == [g.n for g in b.groups.values()]


def test_plain_moments_and_map_from_token_moments(tmp_path: Path) -> None:
    src, tgt = tok_pair()
    docs = docset(6, 2, lengths=LONG)
    _, plain_groups = groups_of(src, tgt)
    plain_m = _moments(src, tgt, docs, plain_groups, tmp_path / "plain")          # a real plain pass
    tok_groups = tokfeat.with_tokens(plain_groups, KIND, int(src.model.embed.weight.shape[1]))
    tokfeat.enable(src, KIND)
    tok_m = _moments(src, tgt, docs, tok_groups, tmp_path / "tok")
    sliced = drop_shared(tok_m, plain_groups)
    _bitwise(sliced, plain_m)

    # through the stats file, mapped (the fit's load) and sliced
    from kvt.config.load import load_globals

    path = tmp_path / "moments.safetensors"
    save_moments(path, tok_m, source=src.spec, receiver=tgt.spec, context_len=DOCS.context_len,
                 slot_schemes={"source": "s1", "receiver": "s1"}, rules=load_globals(), tgt=tgt.cache)
    loaded = drop_shared(load_moments(path, data=atomic.map_bytes(path)), plain_groups)
    _bitwise(loaded, plain_m)

    # the plain reldepth map solved from either
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"})
    maps = []
    for i, m in enumerate((plain_m, loaded)):
        ctx = context(src, tgt, docs, tmp_path / f"fit{i}")
        ctx.moments = lambda m=m: m
        maps.append(stage1_plugin("reldepth_ridge")().fit(cfg, ctx)[0])
    assert maps[0].digest() == maps[1].digest()


def test_drop_shared_refuses_other_groups() -> None:
    src, tgt = tok_pair()
    _, plain_groups = groups_of(src, tgt)
    tok_groups = tokfeat.with_tokens(plain_groups, KIND, 24)
    from kvt.stats.base import GroupMoments, Moments

    gm = {g.name: GroupMoments(group=g, n=1, G=torch.zeros(g.n_features, g.n_features), xs=torch.zeros(g.n_features),
                               C={}, ys={}, yy_diag={}, yy_block=None) for g in tok_groups}
    m = Moments(groups=gm, docs_sha="x", stride=2, n_docs=1, target_cov=False, scheme="s")
    with pytest.raises(ValueError, match="without its shared"):
        drop_shared(m, tok_groups)                    # the token groups themselves are not plain
    with pytest.raises(ValueError, match="groups"):
        drop_shared(m, plain_groups[:1])
    got = drop_shared(m, plain_groups)
    assert [g.group for g in got.groups.values()] == list(plain_groups)
    assert all(g.G.shape == (p.n_features, p.n_features) for g, p in zip(got.groups.values(), plain_groups,
                                                                         strict=True))

