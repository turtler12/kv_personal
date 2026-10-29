"""Stats nodes of token-feature recipes (``stage1.token_features``, ``kvt.maps.tokfeat``): a token-feature fit reads
moments of a different content (its feature groups gain the token block, so a different ``stats_key``), so it must
depend on its OWN stats node, shared by every map with the same docs and token kind, and never on the plain stats node
of its docs (2026-10-23: the runner recomputed ~30-50 GB of plain moments nobody read, and two token fits sharing new
moments raced on one resume slot). The plain stats node keeps its identity (existing plans unchanged). A plain map
whose docs a token-feature map of the pipeline shares reads the token node instead (its moments hold the plain ones as
a sub-block, ``kvt.fit.moments_files``): the plain stats pass is not planned at all."""

from __future__ import annotations

from pathlib import Path

import pytest

from kvt.config.keys import h16, plain
from kvt.methods.base import stage1_plugin
from kvt.pipeline.base import StepKey
from kvt.pipeline.dag import plan
from kvt.pipeline.runner import unneeded_steps
from tests.pipeline.test_pipeline_dag import Q8, ctx_for, errors, job, nodes

PLAIN = ("sup1k", "sup1k_nu16")
TOK = ("s1_tok", "sup1k_tok", "sup1k_tok_r1")
TOKWIN = ("s1_tokwin", "sup1k_tokwin")
ARMS = ["native:source", "map:sup1k", "native:receiver"]


def _fit_stats(dag) -> dict[str, StepKey]:  # noqa: ANN001
    """map -> the one stats node its fit depends on."""
    out = {}
    for f in nodes(dag, "fit"):
        deps = [d for d in f.deps if d.kind == "stats"]
        assert len(deps) == 1, (f.key, deps)
        out[str(f.spec.args["map"])] = deps[0]
    return out


def _sub(tmp_path: Path, name: str) -> Path:
    (tmp_path / name).mkdir()
    return tmp_path / name


def _plain_out(ctx) -> str:  # noqa: ANN001
    """The stats node identity every plan had before the fix (no token_features field), for the docs of the job's
    maps (every recipe here reads sup1k's stage-1 docs)."""
    pair = ctx.pairs[Q8]
    m = next(iter(pair.maps.values())).method
    src, tgt = ctx.models[pair.source], ctx.models[pair.receiver]
    return h16({"format": "kvt-plan-stats-v2", "source": src.identity(), "receiver": tgt.identity(),
                "docs": plain(m.stage1.docs), "target_cov": stage1_plugin(m.stage1.kind).target_cov,
                "globals": ctx.rules.part("docs")})


def test_token_maps_get_one_stats_node_per_kind(tmp_path: Path) -> None:
    ctx = ctx_for(tmp_path, job(Q8, [*PLAIN, *TOK, *TOKWIN], evals=["ruler"], arms=ARMS))
    dag = plan(ctx)
    assert not dag.errors(), errors(dag)
    by_map = _fit_stats(dag)
    assert len(nodes(dag, "stats")) == 2
    tok_node, win_node = by_map["sup1k_tok"], by_map["sup1k_tokwin"]
    assert tok_node != win_node
    assert all(by_map[m] == tok_node for m in TOK)                # ONE capture of the shared token moments
    assert all(by_map[m] == win_node for m in TOKWIN)
    # the plain maps (nu variants) read the embed_t_tm1 node: kvt.fit.moments_files looks for that kind first
    assert all(by_map[m] == tok_node for m in PLAIN)
    assert all(n.spec.out != _plain_out(ctx) for n in nodes(dag, "stats"))   # no plain stats pass
    # each node captures with a map of its own kind (the stats body resolves stats_key from args["map"])
    tf = lambda k: getattr(ctx.pairs[Q8].maps[str(dag.steps[k].spec.args["map"])].method.stage1,  # noqa: E731
                           "token_features", "none")
    assert (tf(tok_node), tf(win_node)) == ("embed_t_tm1", "embed_win")
    by_map = _fit_stats(plan(ctx_for(_sub(tmp_path, "win"), job(Q8, [*PLAIN, *TOKWIN], evals=["ruler"], arms=ARMS))))
    assert all(by_map[m] == by_map["sup1k_tokwin"] for m in PLAIN)   # the only token kind of the job


def test_plain_stats_identity_unchanged(tmp_path: Path) -> None:
    ctx = ctx_for(tmp_path, job(Q8, [*PLAIN], evals=["ruler"], arms=ARMS))
    dag = plan(ctx)
    old = _plain_out(ctx)
    plain_node = dag.steps[_fit_stats(dag)["sup1k"]]
    assert plain_node.key == StepKey("stats", f"{Q8}/{old[:8]}") and plain_node.spec.out == old
    tok = plan(ctx_for(_sub(tmp_path, "tok"), job(Q8, ["sup1k_tok"], evals=["ruler"], arms=["map:sup1k_tok"])))
    assert tok.steps[_fit_stats(tok)["sup1k_tok"]].spec.out != old


def test_token_only_job_pulls_no_plain_stats(tmp_path: Path) -> None:
    ctx = ctx_for(tmp_path, job(Q8, ["sup1k_tok"], evals=["ruler"], arms=["map:sup1k_tok"]))
    dag = plan(ctx)
    assert not dag.errors(), errors(dag)
    stats = nodes(dag, "stats")
    assert len(stats) == 1 and stats[0].spec.out != _plain_out(ctx)
    assert stats[0].spec.args["map"] == "sup1k_tok"


def test_plain_moments_skippable_once_plain_fits_are_done(tmp_path: Path) -> None:
    """The incident: sup1k fitted (its plain moments not on this pod), token fits pending. No plain stats node is
    planned beside the token maps; the token stats node stays needed (the pending token fits read it)."""
    dag = plan(ctx_for(tmp_path, job(Q8, [*PLAIN, *TOK], evals=["ruler"], arms=ARMS)))
    by_map = _fit_stats(dag)
    assert len(nodes(dag, "stats")) == 1 and by_map["sup1k"] == by_map["sup1k_tok"]
    skip = unneeded_steps(dag, {StepKey("fit", f"{Q8}/{m}") for m in PLAIN})
    assert by_map["sup1k_tok"] not in skip


def test_stats_nodes_partition_like_moments_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The DAG's stats nodes group the maps exactly as their real moments keys (``kvt.fit`` ``stats_key``: docs sha,
    stride, context length, feature groups incl. the token block, target_cov) do. Stage-1-only recipes (no stage-2
    data to resolve); the doc set is stubbed by its config (same config = same docs). Needs the pinned tokenizer and
    the HF configs of Qwen3-1.7B / 8B in the local cache (the pod); skipped otherwise."""
    import kvt.fit as kfit
    from kvt.data.base import DocSet

    maps = ["s1_nu8", "s1_nu16", "s1_nu28", "s1_tok", "s1_tokwin"]
    ctx = ctx_for(tmp_path, job(Q8, maps, evals=["ruler"], arms=["map:s1_nu8"]))
    dag = plan(ctx)
    assert not dag.errors(), errors(dag)
    monkeypatch.setattr(kfit, "doc_set", lambda c, cfg, src, tgt, tok: DocSet(spec=cfg.spec_str(), train=(), select=(),
                                                                              sha=h16(plain(cfg))))
    try:
        keys = {m: kfit.fit_inputs(ctx, Q8, m).stats_key for m in maps}
    except (OSError, ValueError) as e:   # no cached tokenizer / HF config on this host
        pytest.skip(f"fit_inputs needs the cached Qwen3 tokenizer and configs: {type(e).__name__}: {e}")
    tok_keys = {m: kfit.fit_inputs(ctx, Q8, m).tok_stats_keys for m in maps}
    made = {keys["s1_tok"], keys["s1_tokwin"]}    # the job's token moments; a plain map reads the first it finds
    read = {m: next((k for k in (keys[m], *tok_keys[m]) if k in made), keys[m]) for m in maps}
    by_map = _fit_stats(dag)
    for a in maps:
        for b in maps:
            assert (by_map[a] == by_map[b]) == (read[a] == read[b]), (a, b)
    assert len(set(keys.values())) == 3           # plain (shared by nu 8/16/28), tok, tokwin
    assert read["s1_nu8"] == keys["s1_tok"]       # the plain maps read the tok moments: no plain pass


def test_context_tap_maps_get_their_own_stats_nodes(tmp_path: Path) -> None:
    """Tapped recipes (``stage1.context_taps``) read wider moments: one stats node per tap set, never the token node,
    and a plain map of the same docs never reads a tapped node (its moments hold no plain sub-block)."""
    maps = ["sup1k_s2", "sup1k_s1_tok", "sup1k_s1_tok_ctx1_r512", "sup1k_s1_tok_ctx12_r512"]
    ctx = ctx_for(tmp_path, job(Q8, maps, evals=["ruler"], arms=["native:source", "map:sup1k_s2",
                                                                    "native:receiver"]))
    dag = plan(ctx)
    assert not dag.errors(), errors(dag)
    by_map = _fit_stats(dag)
    assert len(nodes(dag, "stats")) == 3
    assert len({by_map["sup1k_s1_tok"], by_map["sup1k_s1_tok_ctx1_r512"], by_map["sup1k_s1_tok_ctx12_r512"]}) == 3
    assert by_map["sup1k_s2"] == by_map["sup1k_s1_tok"]
