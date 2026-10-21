"""The config-driven plot renders from a fixture result tree: bars / order / names from the real pair configs; each
bar = a direct ClusterBoot (GlobalsConfig.plot) over EVERY target item its arm has, with ``n=k`` / ``n=k/N``
(DECISIONS #38); paired differences on the common items only; the screen target; chance and qonly lines; footer mix
warnings; a mixed harness lock refuses that group only; not-fitted maps; the "trained <= L" caption; the ladder kind."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from kvt.analysis.plot import PairArtifacts, PlotInputs, build_table, plot
from kvt.analysis.results import item_list_of, pairing
from kvt.analysis.stats import ClusterBoot
from kvt.config.load import build, load_evals, load_models
from kvt.config.schema import PipelineConfig
from kvt.evals.arms import ArtifactRef
from kvt.evals.base import BenchItem, ScoreRow
from kvt.scoring.common import text_sha
from tests.analysis.i_score_tree import BENCH_VERSION, RULES, mapped, native, row, write_result, write_scores

EVALS = load_evals()
MODELS = load_models()
PAIR = "qwen3-1.7b__qwen3-4b"
REF = {"qwen3-4b": ArtifactRef(key="1111222233334444", digest="aaaabbbbccccdddd"),
       "qwen3-8b": ArtifactRef(key="5555666677778888", digest="eeeeffff00001111")}
N_ITEMS = 24
N_BOOT = RULES.plot.n_boot
EVAL_IDS = ("hellaswag", "zebralogic", "quality_off", "deveval")    # suite (plot) order


def _items(eid: str) -> list[BenchItem]:
    opts = {"hellaswag": 4, "quality_off": 4, "zebralogic": None, "deveval": 0}[eid]
    out = []
    for i in range(N_ITEMS):
        k = (3 + i % 3) if opts is None else opts
        out.append(BenchItem(id=f"{eid}-{i:02d}", doc=f"doc{i // 4}", context="c", question="q",
                             options=tuple("abcdef"[:k]), gold="A"))
    return out


ITEMS = {e: item_list_of(_items(e)) for e in EVAL_IDS}


def _pipeline(screen_n: int | None = None, plots: list[dict] | None = None, jobs: list[dict] | None = None
              ) -> PipelineConfig:
    return build(PipelineConfig, {
        "name": "fixture", "gpus": 1, "retries": 0, "retry_backoff_s": [], "allow_paid": False, "screen_n": screen_n,
        "jobs": jobs or [{"pair": PAIR, "maps": ["sup1k"], "controls": [], "evals": list(EVAL_IDS)}],
        "plots": plots or [{"name": "fixture-pair", "kind": "pair", "pair": PAIR}],
        "speed": {}})


def _arms(receiver: str = "qwen3-4b") -> dict[str, object]:
    pair = f"qwen3-1.7b__{receiver}"
    return {"src": native("qwen3-1.7b", "native:source"),
            "map": mapped(pair, "qwen3-1.7b", receiver, digest=REF[receiver].digest, key=REF[receiver].key),
            "recv": native(receiver, "native:receiver"),
            "qonly": native(receiver, "qonly:receiver", kind="qonly")}


def _fill(root: Path, eid: str, arm, p: float, *, n: int = N_ITEMS, seed: int = 0, lock: str | None = None,  # noqa: ANN001
          gpu: str = "NVIDIA H200", commit: str = "dd434e7e") -> dict[str, float]:
    spec = EVALS.evals[eid]
    rng = np.random.default_rng(seed)
    vals = {}
    rows = []
    for i in range(n):
        iid = f"{eid}-{i:02d}"
        ok = bool(rng.random() < p)
        vals[iid] = float(ok)
        served = {"gpu": gpu if i % 2 else "NVIDIA H200", "tf": "5.20.1", "torch": "2.9.1"}
        if spec.mode == "choice":
            rows.append(row(iid, doc=f"doc{i // 4}", finish=None, correct=ok, served=served))
        else:
            rows.append(row(iid, doc=f"doc{i // 4}", text=f"{arm.label} {iid} {ok}", served=served))
    base = write_result(root, spec, arm, MODELS, rows, commit=commit)
    if spec.scorer is not None:
        name = {"letter": "letter@v1", "deveval": "deveval@v2-clean"}[spec.scorer]
        write_scores(base, name, [ScoreRow(id=r.id, pass_="first", text_sha=text_sha(r.text), scorer=name,
                                           harness_lock=lock, correct=vals[r.id] > 0, score=vals[r.id])
                                  for r in rows], lock=lock)
    return vals


def _inputs(root: Path, artifacts: dict | None = None) -> PlotInputs:
    return PlotInputs(artifacts=artifacts if artifacts is not None else
                      {PAIR: PairArtifacts(maps={"sup1k": REF["qwen3-4b"]})},
                      items_of=lambda spec: ITEMS[spec.id], bench_version=lambda b: BENCH_VERSION, root=root)


def _tree(root: Path, **over: dict) -> dict[str, dict[str, dict[str, float]]]:
    arms = _arms()
    out: dict[str, dict[str, dict[str, float]]] = {}
    for k, eid in enumerate(EVAL_IDS):
        out[eid] = {}
        for j, (name, arm) in enumerate(arms.items()):
            if name == "qonly" and eid in ("hellaswag",):
                continue
            kw = {"seed": 10 * k + j, "lock": "a" * 12 if eid == "deveval" else None}
            kw.update(over.get(f"{eid}/{name}", {}))
            out[eid][name] = _fill(root, eid, arm, {"src": 0.3, "map": 0.5, "recv": 0.8, "qonly": 0.2}[name], **kw)
    return out


def _boot(eid: str, keep) -> ClusterBoot:  # noqa: ANN001
    ids, cl = pairing(EVALS.evals[eid], ITEMS[eid], set(keep))
    return ClusterBoot(ids, cl, n_boot=N_BOOT, seed=RULES.plot.boot_seed)


def _same(got, want) -> None:  # noqa: ANN001
    assert got is not None and (got.n, got.mean, got.lo, got.hi, got.items_sha) == (want.n, want.mean, want.lo,
                                                                                   want.hi, want.items_sha)


def test_pair_plot_full(tmp_path: Path) -> None:
    vals = _tree(tmp_path, **{"zebralogic/src": {"gpu": "NVIDIA H100"}})
    pipe = _pipeline()
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path))
    assert [g.eval_id for g in t.groups] == list(EVAL_IDS)
    g = t.groups[1]                                        # zebralogic
    assert [b.label for b in g.bars] == ["Qwen3-1.7B native", "KVLingo generic (sup1k)", "Qwen3-4B native"]
    assert all(b.status == "ok" and b.n_label == f"n={N_ITEMS}" for b in g.bars) and g.N == N_ITEMS
    assert g.qonly is not None
    boot = _boot("zebralogic", vals["zebralogic"]["map"])
    _same(g.bars[1].stat, boot.mean_ci(vals["zebralogic"]["map"]))
    _same(g.bars[1].diffs["vs native:source"], boot.diff_ci(vals["zebralogic"]["map"], vals["zebralogic"]["src"]))
    gap = g.bars[1].diffs["gap_recovered"]
    _same(gap, boot.gap_recovered(vals["zebralogic"]["map"], vals["zebralogic"]["src"], vals["zebralogic"]["recv"],
                                  require_sig=False, require_positive=False))
    assert t.groups[2].chance == 0.25                      # quality_off: configured
    assert g.chance == pytest.approx(np.mean([1 / (3 + i % 3) for i in range(N_ITEMS)]))   # computed from options
    assert t.groups[3].chance is None and t.groups[3].harness_lock == "a" * 12
    h = t.groups[0]                                        # hellaswag: sorted ids, every item its own cluster
    assert h.bars[0].stat is not None and h.bars[0].stat.clusters == N_ITEMS
    assert any("mixes gpu" in w and "Qwen3-1.7B native" in w for w in t.warnings)
    assert any(line.startswith("scorers:") and "deveval@v2-clean" in line for line in t.footer)
    assert any(line.startswith("sup1k = preset kvlingo") and "trained <= " in line for line in t.subtitle)
    out = plot(pipe.plots[0], pipe, phase="full", out=tmp_path / "plots" / "p-full.png", inputs=_inputs(tmp_path))
    assert out.exists() and out.stat().st_size > 10_000
    js = json.loads(out.with_suffix(".json").read_text())
    assert js["inputs_sha"] == t.inputs_sha and js["groups"][1]["bars"][1]["stat"]["mean"] == g.bars[1].stat.mean
    assert js["stats"]["n_boot"] == N_BOOT and js["groups"][1]["bars"][1]["have"] == N_ITEMS


def test_every_arm_shows_all_its_items(tmp_path: Path) -> None:
    """DECISIONS #38: no forced intersection; a partial arm is drawn on its own items with n=k/N, the complete arms on
    all of theirs, and paired statistics use only the common items."""
    vals = _tree(tmp_path, **{"zebralogic/map": {"n": 16}, "deveval/map": {"n": 5}})
    pipe = _pipeline()
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path))
    z = t.groups[1]
    src, m, recv = z.bars
    assert (m.status, m.have, m.want, m.n_label) == ("partial", 16, N_ITEMS, f"n=16/{N_ITEMS}")
    _same(m.stat, _boot("zebralogic", vals["zebralogic"]["map"]).mean_ci(vals["zebralogic"]["map"]))
    _same(src.stat, _boot("zebralogic", vals["zebralogic"]["src"]).mean_ci(vals["zebralogic"]["src"]))
    assert src.stat is not None and src.stat.n == N_ITEMS and src.status == "ok"
    d = m.diffs["vs native:source"]
    assert d is not None and d.n == 16
    common = _boot("zebralogic", vals["zebralogic"]["map"])
    _same(d, common.diff_ci(vals["zebralogic"]["map"], vals["zebralogic"]["src"]))
    assert "1 arm(s) incomplete" in z.note
    js = t.to_json()
    assert js["groups"][1]["bars"][1]["diffs"]["vs native:source"]["n"] == 16


def test_screen_target(tmp_path: Path) -> None:
    _tree(tmp_path, **{"zebralogic/map": {"n": 16}, "deveval/map": {"n": 5}})
    pipe = _pipeline(screen_n=10)
    t = build_table(pipe.plots[0], pipe, phase="screen", inputs=_inputs(tmp_path))
    z = t.groups[1]
    assert z.N == 10 and z.n == N_ITEMS and all(b.status == "ok" for b in z.bars) and "(screen of 24)" in z.label
    d = t.groups[3]
    assert d.N == 10 and (d.bars[1].status, d.bars[1].n_label) == ("partial", "n=5/10") and d.bars[1].stat is not None
    assert "screen" in t.title
    render_out = plot(pipe.plots[0], pipe, phase="screen", out=tmp_path / "s.png", inputs=_inputs(tmp_path))
    assert render_out.exists()


def test_mixed_harness_lock_refuses_that_group_only(tmp_path: Path) -> None:
    _tree(tmp_path, **{"deveval/map": {"lock": "b" * 12}})
    pipe = _pipeline()
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path))
    d = t.groups[3]
    assert d.refused is not None and all(b.status == "refused" and b.stat is None for b in d.bars)
    assert all(b.status == "ok" for g in t.groups[:3] for b in g.bars)
    assert any(w.startswith("WARNING: refused deveval") for w in t.warnings)
    assert plot(pipe.plots[0], pipe, phase="full", out=tmp_path / "r.png", inputs=_inputs(tmp_path)).exists()


def test_unfitted_map_is_pending(tmp_path: Path) -> None:
    _tree(tmp_path)
    pipe = _pipeline()
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path, artifacts={}))
    assert [b.status for b in t.groups[0].bars] == ["ok", "not fitted", "ok"]


def test_ladder(tmp_path: Path) -> None:
    for receiver, seed in (("qwen3-4b", 1), ("qwen3-8b", 2)):
        arms = _arms(receiver)
        _fill(tmp_path, "quality_off", arms["src"], 0.3, seed=0)
        _fill(tmp_path, "quality_off", arms["map"], 0.5, seed=seed)
        _fill(tmp_path, "quality_off", arms["recv"], 0.8, seed=seed + 10)
    jobs = [{"pair": f"qwen3-1.7b__{r}", "maps": ["sup1k"], "controls": [], "evals": ["quality_off"]}
            for r in ("qwen3-4b", "qwen3-8b")]
    plots = [{"name": "ladder", "kind": "ladder", "source": "qwen3-1.7b", "receivers": ["qwen3-4b", "qwen3-8b"],
              "map": "sup1k"}]
    pipe = _pipeline(plots=plots, jobs=jobs)
    arts = {f"qwen3-1.7b__{r}": PairArtifacts(maps={"sup1k": REF[r]}) for r in ("qwen3-4b", "qwen3-8b")}
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path, artifacts=arts))
    (g,) = t.groups
    assert [b.label for b in g.bars] == ["Qwen3-1.7B native", "Qwen3-1.7B→Qwen3-4B map", "Qwen3-4B native",
                                         "Qwen3-1.7B→Qwen3-8B map", "Qwen3-8B native"]
    assert all(b.status == "ok" for b in g.bars)
    assert set(g.bars[3].diffs) >= {"vs native:source", "vs native:qwen3-8b"}
    out = plot(pipe.plots[0], pipe, phase="full", out=tmp_path / "ladder.png",
               inputs=_inputs(tmp_path, artifacts=arts))
    assert out.exists()


def test_legacy_bars_are_labelled(tmp_path: Path) -> None:
    """Bars whose rows were all migrated read `` (LEGACY)``, a mix `` (part LEGACY)``, in the ticks and the JSON."""
    from dataclasses import replace

    from kvt.analysis.plot import Bar

    b = Bar(arm="native:source", role="source", label="Qwen3-1.7B native", legend="", face="", edge="", alpha=1.0,
            stat=None, status="ok", env={"code_commit": ["dd434e7e"]})
    assert (b.legacy, b.tick_label) == ("none", "Qwen3-1.7B native")
    old = replace(b, env={"code_commit": ["legacy"]})
    assert (old.legacy, old.tick_label) == ("all", "Qwen3-1.7B native (LEGACY)")
    mix = replace(b, env={"code_commit": ["dd434e7e", "legacy"]})
    assert (mix.legacy, mix.tick_label) == ("part", "Qwen3-1.7B native (part LEGACY)")
    _tree(tmp_path, **{"zebralogic/src": {"commit": "legacy"}})
    pipe = _pipeline()
    bars = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path)).to_json()["groups"][1]["bars"]
    assert [(x["label"], x["legacy"]) for x in bars] == [("Qwen3-1.7B native (LEGACY)", "all"),
                                                         ("KVLingo generic (sup1k)", "none"), ("Qwen3-4B native", "none")]
