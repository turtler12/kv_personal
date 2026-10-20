"""The config-driven plot renders from a fixture result tree: bars / order / names from the real pair configs, numbers
equal to a direct ClusterBoot on the plotted items, screen common prefix with pending k/N, chance and qonly lines,
footer mix warnings, the harness-lock refusal, not-fitted maps, and the ladder kind."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from kvt.analysis.plot import MixedHarnessLock, PairArtifacts, PlotInputs, build_table, plot
from kvt.analysis.results import item_list_of, pairing
from kvt.analysis.stats import ClusterBoot
from kvt.config.load import build, load_evals, load_models
from kvt.config.schema import PipelineConfig
from kvt.evals.arms import ArtifactRef
from kvt.evals.base import BenchItem, ScoreRow
from kvt.scoring.common import text_sha
from tests.analysis.i_score_tree import BENCH_VERSION, mapped, native, row, write_result, write_scores

EVALS = load_evals()
MODELS = load_models()
PAIR = "qwen3-1.7b__qwen3-4b"
REF = {"qwen3-4b": ArtifactRef(key="1111222233334444", digest="aaaabbbbccccdddd"),
       "qwen3-8b": ArtifactRef(key="5555666677778888", digest="eeeeffff00001111")}
N_ITEMS = 24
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
        "name": "fixture", "gpus": 1, "retries": 0, "retry_backoff_s": [], "push_every_s": 600,
        "push_moments_every_s": 3600, "push_resume_every_s": 1800, "allow_paid": False, "screen_n": screen_n,
        "jobs": jobs or [{"pair": PAIR, "maps": ["sup1k"], "controls": [], "evals": list(EVAL_IDS)}],
        "plots": plots or [{"name": "fixture-pair", "kind": "pair", "pair": PAIR, "source": None, "receivers": [],
                            "map": None}],
        "speed": {}})


def _arms(receiver: str = "qwen3-4b") -> dict[str, object]:
    pair = f"qwen3-1.7b__{receiver}"
    return {"src": native("qwen3-1.7b", "native:source"),
            "map": mapped(pair, "qwen3-1.7b", receiver, digest=REF[receiver].digest, key=REF[receiver].key),
            "recv": native(receiver, "native:receiver"),
            "qonly": native(receiver, "qonly:receiver", kind="qonly")}


def _fill(root: Path, eid: str, arm, p: float, *, n: int = N_ITEMS, seed: int = 0, lock: str | None = None,  # noqa: ANN001
          gpu: str = "NVIDIA H200") -> dict[str, float]:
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
    base = write_result(root, spec, arm, MODELS, rows)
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


def test_pair_plot_full(tmp_path: Path) -> None:
    vals = _tree(tmp_path, **{"zebralogic/src": {"gpu": "NVIDIA H100"}})
    pipe = _pipeline()
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path))
    assert [g.eval_id for g in t.groups] == list(EVAL_IDS)
    g = t.groups[1]                                        # zebralogic
    assert [b.label for b in g.bars] == ["Qwen3-1.7B native", "KVLingo generic (sup1k)", "Qwen3-4B native"]
    assert all(b.status == "ok" for b in g.bars) and g.N == N_ITEMS and g.qonly is not None
    ids, cl = pairing(EVALS.evals["zebralogic"], ITEMS["zebralogic"], N_ITEMS)
    boot = ClusterBoot(ids, cl)
    want = boot.mean_ci(vals["zebralogic"]["map"])
    got = g.bars[1].stat
    assert got is not None and (got.mean, got.lo, got.hi, got.items_sha) == (want.mean, want.lo, want.hi,
                                                                             want.items_sha)
    d = g.bars[1].diffs["vs native:source"]
    assert d is not None and d.mean == pytest.approx(boot.diff_ci(vals["zebralogic"]["map"],
                                                                  vals["zebralogic"]["src"]).mean)
    assert t.groups[2].chance == 0.25                      # quality_off: configured
    assert g.chance == pytest.approx(np.mean([1 / (3 + i % 3) for i in range(N_ITEMS)]))   # computed from options
    assert t.groups[3].chance is None and t.groups[3].harness_lock == "a" * 12
    h = t.groups[0]                                        # hellaswag: sorted ids, every item its own cluster
    assert h.clusters == N_ITEMS
    assert any("mixes gpu" in w and "Qwen3-1.7B native" in w for w in t.warnings)
    assert any(line.startswith("scorers:") and "deveval@v2-clean" in line for line in t.footer)
    out = plot(pipe.plots[0], pipe, phase="full", out=tmp_path / "plots" / "p-full.png", inputs=_inputs(tmp_path))
    assert out.exists() and out.stat().st_size > 10_000
    js = json.loads(out.with_suffix(".json").read_text())
    assert js["inputs_sha"] == t.inputs_sha and js["groups"][1]["bars"][1]["stat"]["mean"] == got.mean


def test_screen_common_prefix_and_pending(tmp_path: Path) -> None:
    _tree(tmp_path, **{"zebralogic/map": {"n": 16}, "deveval/map": {"n": 5}})
    pipe = _pipeline(screen_n=10)
    t = build_table(pipe.plots[0], pipe, phase="screen", inputs=_inputs(tmp_path))
    z = t.groups[1]
    assert z.N == 16 and z.n == N_ITEMS and all(b.status == "ok" for b in z.bars) and "(screen of 24)" in z.label
    d = t.groups[3]
    assert d.N == N_ITEMS and d.bars[1].status == "pending 5/24" and d.bars[1].stat is None
    full = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path))
    assert full.groups[1].bars[1].status == "pending 16/24"
    assert "screen" in t.title
    render_out = plot(pipe.plots[0], pipe, phase="screen", out=tmp_path / "s.png", inputs=_inputs(tmp_path))
    assert render_out.exists()


def test_mixed_harness_lock_refused(tmp_path: Path) -> None:
    _tree(tmp_path, **{"deveval/map": {"lock": "b" * 12}})
    pipe = _pipeline()
    with pytest.raises(MixedHarnessLock):
        build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path))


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
    plots = [{"name": "ladder", "kind": "ladder", "pair": None, "source": "qwen3-1.7b",
              "receivers": ["qwen3-4b", "qwen3-8b"], "map": "sup1k"}]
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
