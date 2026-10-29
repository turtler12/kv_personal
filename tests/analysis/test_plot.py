"""The config-driven plot renders from a fixture result tree: bars / order / names from the real pair configs and the
jobs; each bar = a direct ClusterBoot (GlobalsConfig.plot) over EVERY target item its arm has, with ``n=k`` / ``n=k/N``
(DECISIONS #38); paired differences on the common items only; the screen target; chance and qonly lines; footer mix
warnings; a mixed harness lock refuses that group only; not-fitted maps; the "trained <= L" caption; several pairs in
one plot (the receiver ladder: one hue per receiver, light = map, solid = native) and the arm classes a plot draws."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from kvt.analysis.plot import MAP_TINTS, PairArtifacts, PlotInputs, _tint, build_table, plot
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
MAP4 = "map sup1k"                          # the pair's generic map bar
EVAL_IDS = ("hellaswag@off", "zebralogic@on", "quality@off", "deveval@off")    # the job's (plot) order


def _items(eid: str) -> list[BenchItem]:
    opts = {"zebralogic": None, "deveval": 0, "bcb": 0}.get(eid.split("@")[0], 4)
    out = []
    for i in range(N_ITEMS):
        k = (3 + i % 3) if opts is None else opts
        out.append(BenchItem(id=f"{eid}-{i:02d}", doc=f"doc{i // 4}", context="c", question="q",
                             options=tuple("abcdef"[:k]), gold="A"))
    return out


ITEMS = {e: item_list_of(_items(e)) for e in (*EVAL_IDS, "quality@on", "bcb@off")}


ARMS = ["native:source", "map:sup1k", "native:receiver", "qonly:receiver"]   # the ladder jobs' arms


def _pipeline(screen_n: int | None = None, plots: list[dict] | None = None, jobs: list[dict] | None = None
              ) -> PipelineConfig:
    jobs = jobs or [{"pair": PAIR, "maps": ["sup1k"], "controls": [], "evals": list(EVAL_IDS)}]
    return build(PipelineConfig, {
        "name": "fixture", "gpus": 1, "retries": 0, "retry_backoff_s": [], "allow_paid": False, "screen_n": screen_n,
        "jobs": [{"arms": ARMS, "think": ["off"], **j} for j in jobs],
        "plots": plots or [{"name": "fixture-pair", "pairs": [PAIR], "arms": ["natives", "generic", "qonly"]}],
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
            if name == "qonly" and eid in ("hellaswag@off",):
                continue
            kw = {"seed": 10 * k + j, "lock": "a" * 12 if eid == "deveval@off" else None}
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
    vals = _tree(tmp_path, **{"zebralogic@on/src": {"gpu": "NVIDIA H100"}})
    pipe = _pipeline()
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path))
    assert [g.eval_id for g in t.groups] == list(EVAL_IDS)
    g = t.groups[1]                                        # zebralogic
    assert [b.label for b in g.bars] == ["source native", MAP4, "receiver native"]
    assert all(b.status == "ok" and b.n_label == f"n={N_ITEMS}" for b in g.bars) and g.N == RULES.runner.full_n
    assert f"n < {RULES.runner.full_n}: ran out" in g.detail             # D29: the eval holds fewer than 500 items
    assert [q.arm for q in g.qonly] == []                  # qonly only on long-input datasets (rows exist here too)
    assert [q.arm for q in t.groups[2].qonly] == ["qonly:qwen3-4b"]                          # quality@off
    boot = _boot("zebralogic@on", vals["zebralogic@on"]["map"])
    _same(g.bars[1].stat, boot.mean_ci(vals["zebralogic@on"]["map"]))
    z = vals["zebralogic@on"]
    _same(g.bars[1].diffs["vs native:qwen3-1.7b"], boot.diff_ci(z["map"], z["src"]))
    gap = g.bars[1].diffs["gap_recovered"]
    _same(gap, boot.gap_recovered(z["map"], z["src"], z["recv"],
                                  require_sig=False, require_positive=False))
    assert t.groups[2].chance == 0.25                      # quality_off: configured
    assert g.chance == pytest.approx(np.mean([1 / (3 + i % 3) for i in range(N_ITEMS)]))   # computed from options
    assert t.groups[3].chance is None and t.groups[3].harness_lock == "a" * 12
    h = t.groups[0]                                        # hellaswag: sorted ids, every item its own cluster
    assert h.bars[0].stat is not None and h.bars[0].stat.clusters == N_ITEMS
    assert any("mixes gpu" in w and "source native" in w for w in t.warnings)
    assert any(line.startswith("scorers:") and "deveval@v2-clean" in line for line in t.footer)
    assert any("sup1k = KVLingo, preset kvlingo" in line and "trained <= " in line for line in t.subtitle)
    out = plot(pipe.plots[0], pipe, phase="full", out=tmp_path / "plots" / "p-full.png", inputs=_inputs(tmp_path))
    assert out.exists() and out.stat().st_size > 10_000
    js = json.loads(out.with_suffix(".json").read_text())
    assert js["inputs_sha"] == t.inputs_sha and js["groups"][1]["bars"][1]["stat"]["mean"] == g.bars[1].stat.mean
    assert js["stats"]["n_boot"] == N_BOOT and js["groups"][1]["bars"][1]["have"] == N_ITEMS


def test_every_arm_shows_all_its_items(tmp_path: Path) -> None:
    """DECISIONS #38: no forced intersection; a partial arm is drawn on its own items with n=k/N, the complete arms on
    all of theirs, and paired statistics use only the common items."""
    vals = _tree(tmp_path, **{"zebralogic@on/map": {"n": 16}, "deveval@off/map": {"n": 5}})
    pipe = _pipeline()
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path))
    z = t.groups[1]
    src, m, recv = z.bars
    assert (m.status, m.have, m.want, m.n_label) == ("partial", 16, N_ITEMS, f"n=16/{N_ITEMS}")
    _same(m.stat, _boot("zebralogic@on", vals["zebralogic@on"]["map"]).mean_ci(vals["zebralogic@on"]["map"]))
    _same(src.stat, _boot("zebralogic@on", vals["zebralogic@on"]["src"]).mean_ci(vals["zebralogic@on"]["src"]))
    assert src.stat is not None and src.stat.n == N_ITEMS and src.status == "ok"
    d = m.diffs["vs native:qwen3-1.7b"]
    assert d is not None and d.n == 16
    common = _boot("zebralogic@on", vals["zebralogic@on"]["map"])
    _same(d, common.diff_ci(vals["zebralogic@on"]["map"], vals["zebralogic@on"]["src"]))
    assert "1 arm(s) incomplete" in z.note
    js = t.to_json()
    assert js["groups"][1]["bars"][1]["diffs"]["vs native:qwen3-1.7b"]["n"] == 16


def test_screen_target(tmp_path: Path) -> None:
    _tree(tmp_path, **{"zebralogic@on/map": {"n": 16}, "deveval@off/map": {"n": 5}})
    pipe = _pipeline(screen_n=10)
    t = build_table(pipe.plots[0], pipe, phase="screen", inputs=_inputs(tmp_path))
    z = t.groups[1]
    assert z.N == 10 and z.n == RULES.runner.full_n and all(b.status == "ok" for b in z.bars)
    assert f"n=10 of {RULES.runner.full_n}" in z.detail and "ran out" not in z.detail
    d = t.groups[3]
    assert d.N == 10 and (d.bars[1].status, d.bars[1].n_label) == ("partial", "n=5/10") and d.bars[1].stat is not None
    assert t.title == "Qwen3-1.7B -> Qwen3-4B  (n=10)"
    render_out = plot(pipe.plots[0], pipe, phase="screen", out=tmp_path / "s.png", inputs=_inputs(tmp_path))
    assert render_out.exists()


def test_mixed_harness_lock_refuses_that_group_only(tmp_path: Path) -> None:
    _tree(tmp_path, **{"deveval@off/map": {"lock": "b" * 12}})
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
        _fill(tmp_path, "quality@off", arms["src"], 0.3, seed=0)
        _fill(tmp_path, "quality@off", arms["map"], 0.5, seed=seed)
        _fill(tmp_path, "quality@off", arms["recv"], 0.8, seed=seed + 10)
    jobs = [{"pair": f"qwen3-1.7b__{r}", "maps": ["sup1k"], "controls": [], "evals": ["quality@off"]}
            for r in ("qwen3-4b", "qwen3-8b")]
    plots = [{"name": "ladder", "pairs": [f"qwen3-1.7b__{r}" for r in ("qwen3-4b", "qwen3-8b")]}]
    pipe = _pipeline(plots=plots, jobs=jobs)
    arts = {f"qwen3-1.7b__{r}": PairArtifacts(maps={"sup1k": REF[r]}) for r in ("qwen3-4b", "qwen3-8b")}
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path, artifacts=arts))
    (g,) = t.groups
    assert [b.label for b in g.bars] == ["source native", "map sup1k → Qwen3-4B", "Qwen3-4B native",
                                         "map sup1k → Qwen3-8B", "Qwen3-8B native"]
    assert all(b.status == "ok" for b in g.bars) and not g.qonly        # default arms: natives + generic maps
    assert set(g.bars[3].diffs) >= {"vs native:qwen3-1.7b", "vs native:qwen3-8b", "gap_recovered"}
    src, m4, n4, m8, n8 = g.bars                           # one hue per receiver: light map, solid native
    assert (src.face, src.edge) == ("white", "black") and n4.face == n4.edge == m4.edge != n8.face == m8.edge
    assert m4.face == _tint(n4.face, MAP_TINTS[0]) and m8.face == _tint(n8.face, MAP_TINTS[0]) and not m4.hatch
    assert "Qwen3-1.7B -> Qwen3-4B / Qwen3-8B" in t.title and "light = map" in t.rule_box
    out = plot(pipe.plots[0], pipe, phase="full", out=tmp_path / "ladder.png",
               inputs=_inputs(tmp_path, artifacts=arts))
    assert out.exists()


def test_arm_classes(tmp_path: Path) -> None:
    """``PlotConfig.arms`` picks the arm classes drawn; the default is natives + generic maps (no qonly line)."""
    _tree(tmp_path)
    pipe = _pipeline(plots=[{"name": "natives", "pairs": [PAIR], "arms": ["natives"]},
                            {"name": "dflt", "pairs": [PAIR]}])
    only, dflt = (build_table(c, pipe, phase="full", inputs=_inputs(tmp_path)) for c in pipe.plots)
    assert [b.arm for b in only.groups[1].bars] == ["native:qwen3-1.7b", "native:qwen3-4b"] and not only.groups[1].qonly
    assert pipe.plots[1].arms == ("natives", "generic") and [b.role for b in dflt.groups[1].bars] == [
        "source", "map", "receiver"] and not dflt.groups[1].qonly and "hatched" not in dflt.rule_box


def test_csv_is_the_drawing_source_and_compare(tmp_path: Path) -> None:
    """The tidy CSV carries every bar's exact numbers (n=k/N when partial); --redraw renders from it alone; compare
    prints the plot's means and the paired difference vs the base on the common items."""
    from kvt.analysis.plot import compare, draw, read_csv

    vals = _tree(tmp_path, **{"zebralogic@on/map": {"n": 16}})
    pipe = _pipeline()
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path))
    out = plot(pipe.plots[0], pipe, phase="full", out=tmp_path / "p.png", inputs=_inputs(tmp_path))
    title, rows = read_csv(out.with_suffix(".csv"))
    assert title == t.title
    m = next(r for r in rows if r["eval"] == "zebralogic@on" and r["role"] == "map")
    bar = t.groups[1].bars[1]
    assert (float(m["mean"]), float(m["lo"]), m["n"], m["N"]) == (bar.stat.mean, bar.stat.lo, "16", str(N_ITEMS))
    assert any(r["role"] == "chance" for r in rows)
    out.unlink()
    assert draw(out.with_suffix(".csv"), out).exists()
    lines = compare(t, _inputs(tmp_path), evals=["zebralogic@on"])
    z = vals["zebralogic@on"]
    d = _boot("zebralogic@on", z["map"]).diff_ci(z["map"], z["recv"])
    assert lines[0].startswith("zebralogic@on") and "base receiver native" in lines[0]
    assert any(ln.lstrip().startswith(MAP4) and f"diff {d.mean:+.3f}" in ln and "n=16" in ln for ln in lines)


def test_sections_shading_reasoning_and_omitted(tmp_path: Path) -> None:
    """Sections = the dataset's input length (short / long context; a generation eval sits under its own input
    length), one dataset's two reasoning modes side by side (off first), background = output length (reasoning on =>
    long, else the dataset's tag), an eval with no rows in the pass left out and named in the footer, and one
    provenance line for arms that share it."""
    arms = _arms()
    for k, eid in enumerate(("quality@on", "deveval@off", "hellaswag@off", "quality@off", "zebralogic@on")):
        for j, name in enumerate(("src", "map", "recv")):
            _fill(tmp_path, eid, arms[name], 0.5, seed=10 * k + j, lock="a" * 12 if eid == "deveval@off" else None)
    order = ["quality@on", "deveval@off", "hellaswag@off", "bcb@off", "quality@off", "zebralogic@on"]     # bcb: no rows
    pipe = _pipeline(jobs=[{"pair": PAIR, "maps": ["sup1k"], "controls": [], "evals": order}])
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path))
    assert [(g.eval_id, g.section, g.label, g.reasoning, g.output) for g in t.groups] == [
        ("hellaswag@off", "short context", "HellaSwag", False, "short"),
        ("zebralogic@on", "short context", "ZebraLogic", True, "long"),
        ("quality@off", "long context", "QuALITY", False, "short"),
        ("quality@on", "long context", "QuALITY", True, "long"),
        ("deveval@off", "long context", "DevEval (code)", False, "long")]
    assert t.omitted == ("bcb@off",)
    assert "omitted (no rows in this pass): BigCodeBench (code) (reasoning off; bcb@off)" in t.footer
    assert any(line.startswith("every arm: backend hf;") and "commit dd434e7e" in line for line in t.footer)
    js = t.to_json()
    assert js["omitted"] == ["bcb@off"]
    assert [g["output"] for g in js["groups"]] == ["short", "long", "short", "long", "long"]
    assert plot(pipe.plots[0], pipe, phase="full", out=tmp_path / "mixed.png", inputs=_inputs(tmp_path)).exists()


def test_output_length() -> None:
    """``EvalSpec.output_len`` (the background): reasoning on is always long, else the dataset's ``output``; in the
    configs every choice eval is short output and every code / math / summary eval long."""
    ev = list(EVALS.evals.values())
    assert all(e.output_len == ("long" if e.thinking else e.output) for e in ev)
    on, off = EVALS.evals["quality@on"], EVALS.evals["quality@off"]
    assert (on.output, on.output_len, off.output, off.output_len) == ("short", "long", "short", "short")
    assert all(e.output_len == "short" for e in ev if e.mode == "choice")
    assert all(e.output_len == "long" for e in ev if e.scorer in ("deveval", "bcb", "math500", "qmsum_judge"))


def _lengths(beyond: int = 4) -> object:
    """lengths_of: the first ``beyond`` target items of every eval need more than any window; the others have context
    pieces from 600 to ~23k tokens (several length buckets)."""
    from kvt.evals.lengths import ItemLength

    def of(spec, model: str):  # noqa: ANN001, ANN202
        out = {}
        for k, i in enumerate(ITEMS[spec.id].ids):
            ctx = 600 * 2 ** (k % 6)
            out[i] = ItemLength(context=ctx, prompt=ctx + 50, need=10 ** 7 if k < beyond else ctx + 60)
        return out
    return of


def _by_length_evals(monkeypatch: pytest.MonkeyPatch, min_n: int = 4) -> None:
    """The fixture's zebralogic as a by-length eval, buckets of >= ``min_n`` items (the fixture has 20 per eval)."""
    from kvt.analysis import plot as plot_mod

    monkeypatch.setattr(plot_mod, "BY_LENGTH_EVALS", ("zebralogic",))
    monkeypatch.setattr(plot_mod, "BY_LENGTH_MIN_N", min_n)


def test_window_beyond_and_by_length(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """fair-evals: items beyond the pair's window are never used by any bar and are counted on the group; buckets
    merge to >= BY_LENGTH_MIN_N over the used items; every arm's by-length points use the items all of the pair's
    arms answered and the buckets are formed on those items (a partial map arm narrows the natives too, no item of it
    is dropped); max_prefill and common restrict further; the by-length figure renders."""
    from dataclasses import replace

    from kvt.analysis.plot import render_by_length

    _by_length_evals(monkeypatch)
    vals = _tree(tmp_path, **{"zebralogic@on/map": {"n": 16}})
    pipe = _pipeline()
    inp = replace(_inputs(tmp_path), lengths_of=_lengths(4))
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=inp)
    z = t.groups[1]
    used = set(ITEMS["zebralogic@on"].ids[4:])
    src, m, recv = z.bars
    assert z.beyond == 4 and z.window == 32768 and "4 > 32k skipped" in z.detail
    assert (src.want, src.have, src.status) == (N_ITEMS - 4, N_ITEMS - 4, "ok")
    _same(src.stat, _boot("zebralogic@on", used).mean_ci(vals["zebralogic@on"]["src"]))
    assert m.have == len(used & set(vals["zebralogic@on"]["map"])) and m.n_label == f"n={m.have}/{N_ITEMS - 4}"
    common = used & set(vals["zebralogic@on"]["map"])
    # 600 * 2^(k%6) tokens over the 12 common items: 600 + 1200 (4) | 2400 (2) + 4800 (2) | 9600 (2) + 19200 (2)
    assert list(z.buckets["qwen3-4b"]) == ["<=1.41k", "1.41k-5.66k", "5.66k-22.6k"]
    assert z.buckets["qwen3-4b"]["5.66k-22.6k"] == 14400 and z.buckets["qwen3-4b"]["<=1.41k"] == 900
    assert list(m.by_length) == list(z.buckets["qwen3-4b"])
    assert sum(m.by_length[b].n for b in m.by_length) == len(common) == 12   # every common item on some point
    for x in (src, recv):                                        # the full natives: the map's items, the map's buckets
        assert list(x.by_length) == list(m.by_length) and x.have == len(used)
        assert all(x.by_length[b].items_sha == m.by_length[b].items_sha for b in m.by_length)
    want = {i for k, i in enumerate(ITEMS["zebralogic@on"].ids) if i in common and k % 6 in (0, 1)}
    _same(src.by_length["<=1.41k"], _boot("zebralogic@on", want).mean_ci(vals["zebralogic@on"]["src"]))
    assert not t.groups[0].buckets and not any(b.by_length for b in t.groups[0].bars)   # hellaswag: not by-length
    (fig,) = render_by_length(t, tmp_path / "bl.png")          # one pair: one figure, one panel per eval
    assert fig == tmp_path / "bl.png" and fig.exists() and t.pairs[PAIR][2] == 32768
    js = t.to_json()
    assert js["groups"][1]["beyond"] == 4 and js["groups"][1]["bars"][0]["by_length"]["<=1.41k"]["n"] == len(want)
    # max_prefill: also drop items whose context piece is longer; common: every bar on the shared items
    cut = build(PipelineConfig, {**json.loads(json.dumps({"name": "fixture", "gpus": 1, "retries": 0,
                                                          "retry_backoff_s": [], "allow_paid": False,
                                                          "screen_n": None, "speed": {}})),
                                 "jobs": [{"arms": ARMS, "think": ["off"], "pair": PAIR, "maps": ["sup1k"],
                                           "controls": [], "evals": list(EVAL_IDS)}],
                                 "plots": [{"name": "le", "pairs": [PAIR], "arms": ["natives", "generic"],
                                            "max_prefill": 4800, "common": True}]})
    t2 = build_table(cut.plots[0], cut, phase="full", inputs=inp)
    z2 = t2.groups[1]
    short = {i for k, i in enumerate(ITEMS["zebralogic@on"].ids) if i in used and 600 * 2 ** (k % 6) <= 4800}
    assert z2.over_prefill == len(used) - len(short) and z2.beyond == 4
    shared = short & set(vals["zebralogic@on"]["map"])
    assert all(x.have == len(shared) for x in z2.bars) and "prefill <= 4.69k" in t2.title   # _k: 3 significant digits
    assert all(x.stat is not None and x.stat.n == len(shared) for x in z2.bars)


def test_length_spans_merge_to_the_minimum() -> None:
    """Start buckets (edges between powers of two) merge upward until each holds >= min_n items; a short tail joins
    the bucket before; too few items in all: no buckets; open-ended labels at both ends; RULER's nominal 4k / 8k / 16k
    lengths each land in one bucket."""
    from kvt.analysis.plot import BUCKET_EDGES as E, _k, length_spans

    assert all(E[j] < 1024 * 2 ** (j + 1) < E[j + 1] for j in range(len(E) - 1))   # one power of 2 inside each bucket
    assert (_k(E[0]), _k(E[3]), _k(4096), _k(2 ** 20)) == ("1.41k", "11.3k", "4k", "1M")
    toks = {**{f"a{i}": E[0] - 100 for i in range(20)}, **{f"b{i}": E[0] + 100 for i in range(5)},
            **{f"c{i}": E[1] + 100 for i in range(30)}, **{f"d{i}": E[2] + 100 for i in range(3)}}
    got = length_spans(toks, 15)
    low, mid = f"<={_k(E[0])}", f"{_k(E[0])}-{_k(E[3])}"        # b (5) merges up into c; d (3) is a tail joining it
    assert {k: got[k] for k in ("a0", "b0", "c0", "d0")} == {"a0": low, "b0": mid, "c0": mid, "d0": mid}
    assert length_spans(dict(list(toks.items())[:14]), 15) == {}
    assert set(length_spans({f"x{i}": 600 * 2 ** (i % 13) for i in range(40)}, 40).values()) == {"all"}
    top = length_spans({**{f"x{i}": E[9] - 1 for i in range(5)}, **{f"y{i}": E[-1] + 1 for i in range(5)},
                        **{f"z{i}": 100 for i in range(10)}}, 10)
    assert top["x0"] == top["y0"] == f">{_k(E[8])}" and top["z0"] == low
    ruler = {**{f"r4_{i}": t for i, t in enumerate(np.linspace(3811, 5222, 15).astype(int))},
             **{f"r8_{i}": t for i, t in enumerate(np.linspace(5878, 11102, 15).astype(int))},
             **{f"r16_{i}": t for i, t in enumerate(np.linspace(12528, 22361, 15).astype(int))}}
    spans = length_spans(ruler, 15)
    by_nominal = {n: {lab for i, lab in spans.items() if i.startswith(f"r{n}_")} for n in (4, 8, 16)}
    assert all(len(v) == 1 for v in by_nominal.values()) and len(set.union(*by_nominal.values())) == 3
    rng = np.random.default_rng(0)
    for n in (15, 40, 200):
        spans = length_spans({str(i): int(t) for i, t in enumerate(rng.lognormal(9.5, 1.5, n))}, 15)
        counts = {lab: list(spans.values()).count(lab) for lab in set(spans.values())}
        assert len(spans) == n and min(counts.values()) >= 15


def test_by_length_draws_only_the_long_context_evals(tmp_path: Path) -> None:
    """Only RULER / MRCR / LoCoMo / QuALITY (chat) / LongBench v2 (chat) / the reason4 long evals get by-length points;
    the fixture's evals are none of them, so no by-length figure is written."""
    from dataclasses import replace

    from kvt.analysis.plot import by_length_family, render_by_length

    drawn = {e.dataset: by_length_family(e.dataset) for e in EVALS.evals.values() if by_length_family(e.dataset)}
    assert set(drawn.values()) == {"ruler", "mrcr", "locomo", "quality_chat", "longbench2_chat", "gsminf",
                                   "longreason", "docmath"}
    assert {d for d, f in drawn.items() if f == "ruler"} >= {"ruler", "ruler_vt"} and "quality" not in drawn
    assert "longbench2" not in drawn and all(EVALS.evals[f"{d}@{EVALS.datasets[d][0]}"].input == "long" for d in drawn)
    _tree(tmp_path)
    pipe = _pipeline()
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=replace(_inputs(tmp_path), lengths_of=_lengths(4)))
    assert not any(g.buckets or any(b.by_length for b in g.bars) for g in t.groups)
    assert render_by_length(t, tmp_path / "bl.png") == [] and (tmp_path / "bl.csv").exists()


def test_by_length_csv_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The by-length CSV holds every drawn point (map, receiver and source natives, receiver no-context, chance) with
    the table's numbers, and the figure redraws from the CSV alone."""
    from dataclasses import replace

    from kvt.analysis.plot import by_length_rows, draw_by_length, read_csv, render_by_length

    _by_length_evals(monkeypatch)
    _tree(tmp_path)
    pipe = _pipeline()
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=replace(_inputs(tmp_path), lengths_of=_lengths(4)))
    (png,) = render_by_length(t, tmp_path / "x-by-length.png")
    note, rows = read_csv(tmp_path / "x-by-length.csv")
    assert t.inputs_sha in note and rows == [{k: str(v) for k, v in r.items()} for r in by_length_rows(t)]
    z = t.groups[1]
    bars = {b.arm: b for b in (*z.bars, *z.qonly)}
    assert {r["role"] for r in rows} == {"map", "receiver", "source", "chance"}   # qonly: long-context evals only
    assert {r["eval"] for r in rows} == {"zebralogic@on"} and z.chance is not None
    for r in rows:
        if r["role"] == "chance":
            assert (r["n"], float(r["mean"]), float(r["x"])) == ("", z.chance, z.buckets["qwen3-4b"][r["bucket"]])
            continue
        st = bars[r["arm"]].by_length[r["bucket"]]
        assert (int(r["n"]), float(r["mean"]), float(r["x"])) == (st.n, st.mean, z.buckets["qwen3-4b"][r["bucket"]])
    png.unlink()
    assert draw_by_length(tmp_path / "x-by-length.csv", png) == [png] and png.exists()


def test_by_length_tells_maps_of_a_pair_apart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Side-by-side recipes (tokfeat ladder: sup1k vs sup1k_tok): two maps of one pair are solid lines in purple
    shades with different markers (first map "o" in LINE_MAP, as a one-map figure)."""
    from dataclasses import replace

    import matplotlib.axes

    from kvt.analysis.plot import LINE_MAP, LINE_MAP_SHADES, MAP_MARKERS, render_by_length

    _by_length_evals(monkeypatch)
    _tree(tmp_path)
    pipe = _pipeline()
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=replace(_inputs(tmp_path), lengths_of=_lengths(4)))
    seen: list[object] = []
    real = matplotlib.axes.Axes.plot

    def spy(self, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        if len(a) > 2 and a[2] == "-":
            seen.append((k.get("marker"), k.get("color")))
        return real(self, *a, **k)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", spy)
    render_by_length(t, tmp_path / "one.png")
    assert seen and set(seen) == {("o", LINE_MAP)}                       # one map: purple
    two = replace(t, groups=tuple(replace(g, bars=tuple(x for b in g.bars for x in (
        (b, replace(b, arm=b.arm.replace("map:sup1k", "map:sup1k_tok"))) if b.role == "map" else (b,))))
        for g in t.groups))
    seen.clear()
    (fig,) = render_by_length(two, tmp_path / "two.png")
    assert fig.exists() and set(seen) == set(zip(MAP_MARKERS[:2], LINE_MAP_SHADES[:2], strict=True))
    assert seen.count(("o", LINE_MAP)) == seen.count(("s", LINE_MAP_SHADES[1]))


def test_by_length_one_panel_per_eval_arm_colours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The by-length figure: one panel per by-length eval (BY_LENGTH_EVALS order, the table's names); colour carries
    the arm in every panel (source blue dotted, receiver red dashed, map purple solid, receiver no-context grey
    dashed, chance grey), the same colours as the -bybucket plot."""
    from dataclasses import replace

    import matplotlib.figure

    from kvt.analysis import plot as P

    monkeypatch.setattr(P, "BY_LENGTH_EVALS", ("zebralogic", "quality"))
    monkeypatch.setattr(P, "BY_LENGTH_MIN_N", 4)
    _tree(tmp_path)
    pipe = _pipeline()
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=replace(_inputs(tmp_path), lengths_of=_lengths(4)))
    figs: list[object] = []
    real = matplotlib.figure.Figure.savefig

    def spy(self, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        figs.append(self)
        return real(self, *a, **k)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", spy)
    (png,) = P.render_by_length(t, tmp_path / "bl.png")
    assert png.exists() and len(figs) == 1
    panels = [ax for ax in figs[0].axes if ax.get_visible()]
    by_id = {g.eval_id: g for g in t.groups}
    assert [ax.get_title(loc="left") for ax in panels] == [by_id["zebralogic@on"].label, by_id["quality@off"].label]
    want = {(P.LINE_SOURCE, ":"), (P.LINE_RECEIVER, "--"), (P.LINE_MAP, "-"), (P.CHANCE_COLOR, "-")}
    assert EVALS.evals["quality@off"].input == "long" and EVALS.evals["zebralogic@on"].input == "short"
    for ax, qonly in zip(panels, (False, True), strict=True):   # receiver no-context: on the long-context eval
        drawn = {(ln.get_color(), ln.get_linestyle()) for ln in ax.get_lines() if ln.get_linestyle() != "None"}
        assert want | ({(P.LINE_QONLY, "--")} if qonly else set()) <= drawn and ax.get_ylim() == (0.0, 1.0) and ax.get_xscale() == "log"
        assert (P.TRAINED_COLOR, "-.") in drawn                          # the trained-length marker, every panel
    assert panels[0].get_xlim() == panels[1].get_xlim()                 # one shared x range
    legend = {h.get_label(): (h.get_color(), h.get_linestyle()) for h in figs[0].legends[0].legend_handles}
    assert legend["chance"] == (P.CHANCE_COLOR, "-") and legend["map (95% CI, n)"] == (P.LINE_MAP, "-")
    roles = [next(r for r in P.LEGEND_ORDER if v[0] == {"source": P.LINE_SOURCE, "receiver": P.LINE_RECEIVER,
                                                         "map": P.LINE_MAP, "qonly": P.LINE_QONLY,
                                                         "chance": P.CHANCE_COLOR, "trained": P.TRAINED_COLOR}.get(r))
             for v in legend.values()]
    assert roles == ["source", "receiver", "map", "qonly", "chance", "trained"]    # the legend in LEGEND_ORDER
    assert {v for k, v in legend.items() if k.endswith(" no-context")} == {(P.LINE_QONLY, "--")}
    assert {v for k, v in legend.items() if k.endswith(" native")} == {(P.LINE_SOURCE, ":"), (P.LINE_RECEIVER, "--")}


def test_lenient_segment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A format-lenient side score > strict + 0.01 draws a light grey segment and one legend entry from the CSV's
    ``lenient`` column; strict bars are unchanged and an old CSV without the column still redraws."""
    import csv

    import matplotlib.axes

    from kvt.analysis.plot import LENIENT_COLOR, LENIENT_LABEL, draw, read_csv, render
    from kvt.analysis.results import result_base
    from kvt.scoring import base as scoring_base

    vals = _tree(tmp_path)
    pipe = _pipeline()
    before = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path))
    name = "deveval_lenient@v1"
    monkeypatch.setitem(scoring_base.LENIENT, "deveval", name)
    spec, arms = EVALS.evals["deveval@off"], _arms()
    for key, bump in (("recv", True), ("map", False)):
        base = result_base(spec, arms[key], models=MODELS, rules=RULES, bench_version=BENCH_VERSION, root=tmp_path)
        v = {i: 1.0 if bump else x for i, x in vals["deveval@off"][key].items()}
        write_scores(base, name, [ScoreRow(id=i, pass_="first", text_sha=text_sha(f"{arms[key].label} {i} {x > 0}"),
                                           scorer=name, harness_lock="a" * 12, correct=v[i] > 0, score=v[i])
                                  for i, x in vals["deveval@off"][key].items()], lock="a" * 12)
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path))
    src, mp, recv = t.groups[3].bars
    assert src.lenient is None and recv.lenient == 1.0 and mp.lenient == pytest.approx(mp.stat.mean)
    assert [b.stat for b in t.groups[3].bars] == [b.stat for b in before.groups[3].bars]
    assert all(b.lenient is None for g in t.groups[:3] for b in g.bars)
    bars: list[object] = []
    labels: list[str] = []
    real_bar, real_legend = matplotlib.axes.Axes.bar, matplotlib.axes.Axes.legend

    def bar_spy(self, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        bars.append((k.get("color"), k.get("bottom")))
        return real_bar(self, *a, **k)

    def legend_spy(self, *a, handles=(), **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        labels.extend(h.get_label() for h in handles)
        return real_legend(self, *a, handles=handles, **k)

    monkeypatch.setattr(matplotlib.axes.Axes, "bar", bar_spy)
    monkeypatch.setattr(matplotlib.axes.Axes, "legend", legend_spy)
    out = render(t, tmp_path / "l.png")                     # the main chart only (plot() also draws the breakdown)
    _, rows = read_csv(out.with_suffix(".csv"))
    dv = {r["role"]: r["lenient"] for r in rows if r["eval"] == "deveval@off"}
    assert (dv["source"], dv["receiver"]) == ("", "1.0") and float(dv["map"]) == pytest.approx(mp.stat.mean)
    assert [b for b in bars if b[0] == LENIENT_COLOR] == [(LENIENT_COLOR, recv.stat.mean)]   # map: no gain, no segment
    assert labels.count(LENIENT_LABEL) == 1
    bars.clear()
    labels.clear()
    assert draw(out.with_suffix(".csv"), tmp_path / "redraw.png").exists()
    assert [b for b in bars if b[0] == LENIENT_COLOR] == [(LENIENT_COLOR, recv.stat.mean)]
    title, rows = read_csv(out.with_suffix(".csv"))         # an old CSV (no lenient column) still redraws
    old = tmp_path / "old.csv"
    with old.open("w", encoding="utf-8") as f:
        f.write(f"# {title}\n")
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "lenient"], extrasaction="ignore",
                           lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    bars.clear()
    labels.clear()
    assert draw(old, tmp_path / "old.png").exists() and LENIENT_LABEL not in labels
    assert not any(b[0] == LENIENT_COLOR for b in bars)


def test_withbreakdown_splits_by_the_eval_category(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An eval with ``plot_split`` keeps one group on the main plot and one sub-group per category (CIs on that
    category's items, same ClusterBoot) on the -withbreakdown plot + CSV; other evals stay one group."""
    import dataclasses

    import kvt.analysis.plot as P
    from kvt.analysis.plot import breakdown_path, read_csv

    vals = _tree(tmp_path)
    reg = dataclasses.replace(EVALS, evals={**EVALS.evals, "hellaswag@off": dataclasses.replace(
        EVALS.evals["hellaswag@off"], plot_split="category")})
    real = P._load
    monkeypatch.setattr(P, "_load", lambda inp: (reg, *real(inp)[1:]))
    cat = {f"hellaswag@off-{i:02d}": "b" if i % 3 else "a" for i in range(N_ITEMS)}
    items = {**ITEMS, "hellaswag@off": dataclasses.replace(ITEMS["hellaswag@off"],
                                                          meta={i: {"category": c} for i, c in cat.items()})}
    inp = dataclasses.replace(_inputs(tmp_path), items_of=lambda spec: items[spec.id])
    pipe = _pipeline()
    main = build_table(pipe.plots[0], pipe, phase="full", inputs=inp)
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=inp, breakdown=True)
    assert [g.eval_id for g in main.groups] == list(EVAL_IDS)
    assert [(g.eval_id, g.category, g.label) for g in t.groups[:2]] == [
        ("hellaswag@off", "a", "HellaSwag: a (n=8)"), ("hellaswag@off", "b", "HellaSwag: b (n=16)")]
    assert [g.eval_id for g in t.groups[2:]] == list(EVAL_IDS[1:]) and t.groups[2].category is None
    a = {i: v for i, v in vals["hellaswag@off"]["map"].items() if cat[i] == "a"}
    _same(t.groups[0].bars[1].stat, _boot("hellaswag@off", a).mean_ci(a))
    out = plot(pipe.plots[0], pipe, phase="full", out=tmp_path / "p-full.png", inputs=inp)
    assert breakdown_path(out).exists() and "category" not in read_csv(out.with_suffix(".csv"))[1][0]
    assert P.by_bucket_path(out).exists() and {r["eval"] for r in read_csv(P.by_bucket_path(out).with_suffix(".csv"))[1]
                                               } == {"hellaswag@off"}   # the -bybucket figure: split evals only
    _, rows = read_csv(breakdown_path(out).with_suffix(".csv"))
    m = next(r for r in rows if r["eval"] == "hellaswag@off" and r["category"] == "a" and r["role"] == "map")
    assert (m["n"], float(m["mean"])) == ("8", t.groups[0].bars[1].stat.mean)


def test_partial_and_retry_pending_bars_are_hollow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A partial bar (fewer items, or items still waiting for their retry) draws hollow, hatched, labelled
    ``partial k/N`` with one legend entry; complete bars keep their fill."""
    import dataclasses

    import matplotlib.axes

    from kvt.analysis import plot as plot_mod
    from kvt.analysis.plot import PARTIAL_LABEL, render

    _tree(tmp_path, **{"zebralogic@on/map": {"n": 16}})
    real_values = plot_mod.values

    def values(spec, arm, **kw):  # noqa: ANN001, ANN003, ANN202
        v = real_values(spec, arm, **kw)
        return dataclasses.replace(v, retry_pending=1) if spec.id == "quality@off" and arm.kind == "mapped" else v

    monkeypatch.setattr(plot_mod, "values", values)
    pipe = _pipeline()
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path))
    assert [b.status for b in t.groups[1].bars] == ["ok", "partial", "ok"]
    assert [b.status for b in t.groups[2].bars] == ["ok", "partial", "ok"]       # all items, one retry missing
    assert "1 arm(s) incomplete" in t.groups[2].note
    faces: list[object] = []
    texts: list[str] = []
    labels: list[str] = []
    real_bar, real_text, real_legend = matplotlib.axes.Axes.bar, matplotlib.axes.Axes.text, matplotlib.axes.Axes.legend

    def bar_spy(self, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        faces.append((k.get("color"), k.get("hatch")))
        return real_bar(self, *a, **k)

    def text_spy(self, x, y, s, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        texts.append(s)
        return real_text(self, x, y, s, *a, **k)

    def legend_spy(self, *a, handles=(), **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        labels.extend(h.get_label() for h in handles)
        return real_legend(self, *a, handles=handles, **k)

    monkeypatch.setattr(matplotlib.axes.Axes, "bar", bar_spy)
    monkeypatch.setattr(matplotlib.axes.Axes, "text", text_spy)
    monkeypatch.setattr(matplotlib.axes.Axes, "legend", legend_spy)
    render(t, tmp_path / "p.png")
    assert faces.count(("none", "//")) == 2
    assert f"partial 16/{N_ITEMS}" in texts and f"partial {N_ITEMS}/{N_ITEMS}" in texts
    assert labels.count(PARTIAL_LABEL) == 1


def _bucket_table() -> object:
    """A synthetic breakdown table: GSM-Infinite by length bucket (built out of rank order, q-only missing from 64k+,
    the map pending at 16k-64k, chance differing per category), ZebraLogic by size word, and one unsplit eval."""
    from kvt.analysis.plot import Bar, Group, Table
    from kvt.analysis.stats import Stat

    def bar(arm: str, role: str, label: str, face: str, mean: float | None, n: int = 10, want: int = 10) -> Bar:
        st = None if mean is None else Stat(n=n, mean=mean, lo=mean - 0.1, hi=mean + 0.04, items_sha="x")
        return Bar(arm=arm, pair=PAIR, role=role, label=label, face=face, edge="black" if face == "white" else face,
                   hatch="", stat=st, status="ok" if mean is not None else "pending", env={}, have=n if mean else 0,
                   want=want)

    def group(eid: str, label: str, cat: str | None, means: tuple[float | None, ...], qonly: float | None,
              n: int = 10, chance: float | None = None) -> Group:
        bars = (bar("native:qwen3-1.7b", "source", "source native", "white", means[0], n, n),
                bar("map:sup1k@" + PAIR, "map", "map sup1k", "#80b9d8", means[1], n, n),
                bar("native:qwen3-4b", "receiver", "receiver native", "#0072B2", means[2], n, n))
        q = () if qonly is None else (bar("qonly:qwen3-4b", "qonly", "receiver no-context", "#404040", qonly, n, n),)
        return Group(eval_id=eid, label=label if cat is None else f"{label}: {cat} (n={n})", detail=f"n={n}",
                     dataset=eid.split("@")[0], section="long context", reasoning=True, output="long", n=n, N=n,
                     clusters=n, chance=chance, bars=bars, qonly=q, scorer=None, harness_lock=None, note="",
                     category=cat)

    groups = (group("gsminf@on", "GSM-Infinite", "64k+", (0.2, 0.3, 0.4), None, 7, 0.25),
              group("gsminf@on", "GSM-Infinite", "0-16k", (0.6, 0.7, 0.8), 0.1, 12, 0.2),
              group("gsminf@on", "GSM-Infinite", "16k-64k", (0.4, None, 0.6), 0.05, 9, 0.25),
              group("hellaswag@off", "HellaSwag", None, (0.5, 0.5, 0.5), 0.3),
              *(group("zebralogic_r@on", "ZebraLogic", c, (0.9 - 0.2 * k, 0.8 - 0.2 * k, 0.95 - 0.2 * k), None)
                for k, c in enumerate(("small", "medium", "large", "xlarge"))))
    return Table(plot="fx", phase="screen", title="A -> B (n=12) — by category", subtitle=(), groups=groups,
                 footer=(), warnings=(), rule_box="", inputs_sha="0" * 16, stats=RULES.plot)


def test_by_bucket_lines_follow_the_breakdown_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The -bybucket figure: its CSV is the breakdown table's split rows; one panel per split eval, categories in
    _category_rank order with n on the ticks, one line per arm in the table's arm order, and a
    gap (NaN, never 0) where an arm has no number for a category, each point's CI bar = its table CI, chance per
    category, line colours by arm (LINE_*, not the bar colours); a plot without split evals writes nothing and removes
    a stale figure."""
    import dataclasses
    import math

    import matplotlib.axes

    from kvt.analysis.plot import (
        CHANCE_COLOR,
        LINE_MAP,
        LINE_QONLY,
        LINE_RECEIVER,
        LINE_SOURCE,
        by_bucket_path,
        draw_by_bucket,
        read_csv,
        render_by_bucket,
        table_rows,
    )

    t = _bucket_table()
    lines: list[tuple[str, list[float], str]] = []
    ticks: list[list[str]] = []
    bars: list[tuple[float, float, float]] = []
    real_plot, real_ticks = matplotlib.axes.Axes.plot, matplotlib.axes.Axes.set_xticks
    real_err = matplotlib.axes.Axes.errorbar

    def plot_spy(self, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        lines.append((k["label"], list(a[1]), k["color"]))
        return real_plot(self, *a, **k)

    def ticks_spy(self, pos, labels=None, **k):  # noqa: ANN001, ANN003, ANN202
        ticks.append(list(labels))
        return real_ticks(self, pos, labels, **k)

    def err_spy(self, x, y, yerr, **k):  # noqa: ANN001, ANN003, ANN202
        bars.append((y, y - yerr[0][0], y + yerr[1][0]))
        return real_err(self, x, y, yerr=yerr, **k)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", plot_spy)
    monkeypatch.setattr(matplotlib.axes.Axes, "errorbar", err_spy)
    monkeypatch.setattr(matplotlib.axes.Axes, "set_xticks", ticks_spy)
    png = render_by_bucket(t, by_bucket_path(tmp_path / "fx-screen.png"))
    assert png == tmp_path / "fx-screen-bybucket.png" and png.exists()
    _, rows = read_csv(png.with_suffix(".csv"))
    split = dataclasses.replace(t, groups=tuple(g for g in t.groups if g.category is not None))
    assert rows == [{k: str(v) for k, v in r.items()} for r in table_rows(split)]
    assert ticks == [["0-16k\nn=12", "16k-64k\nn=9", "64k+\nn=7"],
                     ["small\nn=10", "medium\nn=10", "large\nn=10", "xlarge\nn=10"]]
    nan = math.nan
    want = [("source native", [0.6, 0.4, 0.2], LINE_SOURCE), ("map sup1k", [0.7, nan, 0.3], LINE_MAP),
            ("receiver native", [0.8, 0.6, 0.4], LINE_RECEIVER), ("receiver no-context", [0.1, 0.05, nan], LINE_QONLY),
            ("chance", [0.2, 0.25, 0.25], CHANCE_COLOR),
            ("source native", [0.9, 0.7, 0.5, 0.3], LINE_SOURCE), ("map sup1k", [0.8, 0.6, 0.4, 0.2], LINE_MAP),
            ("receiver native", [0.95, 0.75, 0.55, 0.35], LINE_RECEIVER)]
    assert [(lab, col) for lab, _, col in lines] == [(lab, col) for lab, _, col in want]
    for (_, ys, _), (_, ws, _) in zip(lines, want, strict=True):
        assert [math.isnan(y) for y in ys] == [math.isnan(w) for w in ws]
        assert [y for y in ys if not math.isnan(y)] == pytest.approx([w for w in ws if not math.isnan(w)])
    cis = sorted((b.stat.mean, b.stat.lo, b.stat.hi) for g in split.groups for b in (*g.bars, *g.qonly) if b.stat)
    assert sorted(bars) == pytest.approx(cis)
    png.unlink()
    lines.clear()
    assert draw_by_bucket(png.with_suffix(".csv"), png) == png and png.exists() and len(lines) == len(want)
    plain = dataclasses.replace(t, groups=tuple(g for g in t.groups if g.category is None))
    for stale in ("none-bybucket.png", "none-bybucket.csv"):
        (tmp_path / stale).write_text("old")
    assert render_by_bucket(plain, tmp_path / "none-bybucket.png") is None and not list(tmp_path.glob("none*"))


def test_a_too_long_item_is_answered_by_none(tmp_path: Path) -> None:
    """An item one arm recorded too_long leaves every bar and paired difference (the others answered it): n=23 of 24,
    every bar complete, noted in the group detail; compare uses the same items."""
    from dataclasses import replace

    from kvt.analysis.plot import compare

    vals = _tree(tmp_path, **{"zebralogic@on/recv": {"n": N_ITEMS - 1}})
    long = f"zebralogic@on-{N_ITEMS - 1:02d}"
    write_result(tmp_path, EVALS.evals["zebralogic@on"], _arms()["recv"], MODELS,
                 [replace(row(long, doc=f"doc{(N_ITEMS - 1) // 4}"), finish="too_long", text=None)])
    pipe = _pipeline()
    t = build_table(pipe.plots[0], pipe, phase="full", inputs=_inputs(tmp_path))
    z = t.groups[1]
    assert all(b.status == "ok" and b.have == b.want == N_ITEMS - 1 for b in z.bars) and "1 too long" in z.detail
    keep = {k: v for k, v in vals["zebralogic@on"]["map"].items() if k != long}
    boot = _boot("zebralogic@on", keep)
    _same(z.bars[1].stat, boot.mean_ci(keep))
    recv = vals["zebralogic@on"]["recv"]
    _same(z.bars[1].diffs["vs native:qwen3-4b"], boot.diff_ci(keep, recv))
    assert any(f"n={N_ITEMS - 1}" in ln for ln in compare(t, _inputs(tmp_path), evals=["zebralogic@on"])
               if ln.lstrip().startswith(MAP4))
