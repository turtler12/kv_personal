"""The runner on fake steps (``tests/pipeline/fake_step.py``): multi-GPU packing, crash / OOM / retry, exhausted
retries blocking descendants, "exit 0 but not done", idempotent restart, lease expiry / adoption, pause, claim loss."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path

import pytest

from kvt import paths
from kvt.config.load import load_globals
from kvt.config.schema import PipelineConfig, SpeedConfig
from kvt.pipeline import runner as runner_mod
from kvt.pipeline.base import Resources, StepKey
from kvt.pipeline.dag import Dag, Node, StepSpec
from kvt.pipeline.ledger import Ledger
from kvt.pipeline.runner import EXIT_FAILED, EXIT_OK, EXIT_STOPPED, EXIT_WRITER, IoWorker, Runner, visible_devices
from kvt.pipeline.scheduler import Scheduler

FAKE = Path(__file__).with_name("fake_step.py")
REPO = Path(__file__).resolve().parents[2]
RULES = load_globals().runner


@dataclass
class FakeBody:
    key: str
    spec_dir: Path
    resume: tuple[str, ...] = ()

    def outputs(self) -> tuple[str, ...]:
        return ()

    def inputs(self) -> tuple[str, ...]:
        return ()

    def resume_rels(self) -> tuple[str, ...]:
        return self.resume

    def result_key(self) -> str | None:
        return None

    def done(self) -> bool:
        return (self.spec_dir / "done" / self.key).exists()

    def run(self, ctx: object) -> None:  # the runner never calls it (subprocess)
        raise AssertionError


@dataclass
class FakeFitBody(FakeBody):
    base: tuple[str, ...] = ()

    def stage1_base_rels(self) -> tuple[str, ...]:
        return self.base


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(paths.ENV_HOT, str(tmp_path / "hot"))
    monkeypatch.setenv(paths.ENV_DURABLE, str(tmp_path / "durable"))
    monkeypatch.setenv(paths.ENV_POD, "pod-t")
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)   # the runner maps step GPUs through its own list
    (tmp_path / "spec").mkdir()
    return tmp_path / "spec"


def pipe(gpus: int, retries: int = 3, backoff: tuple[int, ...] = (0, 0, 0)) -> PipelineConfig:
    return PipelineConfig(name="fake", gpus=gpus, retries=retries, retry_backoff_s=backoff, allow_paid=False,
                          screen_n=None, jobs=(), plots=(), speed=SpeedConfig(option_batch=4, cuda_graphs=True))


def make_dag(spec_dir: Path, steps: dict[str, dict], ledger: Ledger) -> tuple[Dag, dict[str, StepKey]]:
    """``steps``: name -> {"kind", "gpus", "deps": [names], "plan": [...], "sleep"}."""
    keys = {name: StepKey(s.get("kind", "eval"), f"{i:016x}") for i, (name, s) in enumerate(steps.items())}
    nodes: dict[StepKey, Node] = {}
    for name, s in steps.items():
        k = keys[name]
        body = {"plan": s.get("plan", ["ok"]), "sleep": s.get("sleep", 0.0), "ledger": str(ledger.path)}
        (spec_dir / f"{k}.json").write_text(json.dumps(body))
        res = s.get("res") or Resources(gpus=s.get("gpus", 0), cpu_threads=s.get("threads", 2), host_ram_gb=1.0)
        spec = StepSpec(kind=k.kind, phase=s.get("phase"), out=name, extent={}, args={"name": name})
        nodes[k] = Node(key=k, deps=tuple(keys[d] for d in s.get("deps", [])), phase=s.get("phase"), spec=spec,
                        res=res, label=name, _body=(FakeFitBody if "base" in s else FakeBody)(
                            str(k), spec_dir, tuple(s.get("resume", ())), *([tuple(s["base"])] if "base" in s else [])))
    return Dag(steps=nodes, pipeline="fake"), keys


def make_runner(spec_dir: Path, dag: Dag, ledger: Ledger, p: PipelineConfig, io: IoWorker | None = None) -> Runner:
    def command(key: StepKey) -> list[str]:
        return [sys.executable, str(FAKE), "step", str(key), str(spec_dir)]

    return Runner(dag, pipeline=p, rules=RULES, ledger=ledger, scheduler=Scheduler(p.gpus), command=command, io=io,
                  tick_s=0.02, cwd=REPO)


def runs(spec_dir: Path) -> list[dict]:
    f = spec_dir / "runs.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def drive(r: Runner, timeout: float = 60.0) -> int:
    r.start()
    t0 = time.time()
    while r.tick():
        assert time.time() - t0 < timeout, "runner did not finish"
        time.sleep(0.02)
    return r.exit_code()


def test_multi_gpu_packing_never_colocates(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    steps = {"a": {"gpus": 2, "sleep": 0.4}, "b": {"gpus": 1, "sleep": 0.4}, "c": {"gpus": 1, "sleep": 0.4},
             "d": {"gpus": 3, "sleep": 0.2}, "e": {"gpus": 0, "sleep": 0.1}, "f": {"gpus": 2, "deps": ["a"]}}
    dag, keys = make_dag(env, steps, led)
    assert drive(make_runner(env, dag, led, pipe(4))) == EXIT_OK
    rs = runs(env)
    assert len(rs) == 6
    sets = {}
    for r in rs:
        ids = tuple(int(x) for x in r["gpus"].split(",")) if r["gpus"] else ()
        assert ids == tuple(range(ids[0], ids[0] + len(ids))) if ids else True      # contiguous
        sets[r["key"]] = (ids, r["t0"], r["t1"])
        assert len(ids) == steps[next(n for n, k in keys.items() if str(k) == r["key"])]["gpus"]
    items = list(sets.values())
    for i, (g1, s1, e1) in enumerate(items):
        for g2, s2, e2 in items[i + 1:]:
            if set(g1) & set(g2):
                assert e1 <= s2 or e2 <= s1, "two steps shared a GPU at the same time"
    first = {r["key"]: r for r in rs}
    assert first[str(keys["f"])]["t0"] >= first[str(keys["a"])]["t1"]           # deps respected
    assert first[str(keys["a"])]["omp"] == "2"                                  # threads exported per step


def test_crash_then_retry_succeeds(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"x": {"plan": ["crash", "crash", "ok"]}}, led)
    assert drive(make_runner(env, dag, led, pipe(1))) == EXIT_OK
    row = led.row(keys["x"])
    assert row["status"] == "done" and row["attempt"] == 3
    names = [e["event"] for e in led.events(keys["x"])]
    assert names.count("retry") == 2 and names[-1] == "done"
    logs = sorted(paths.hot(paths.run_log_rel("fake", dag.steps[keys["x"]].step_id, "pod-t", 1)).parent.glob("*.log"))
    assert [p.name for p in logs] == ["pod-t-1.log", "pod-t-2.log", "pod-t-3.log"]
    events = paths.hot(paths.run_events_rel("fake", "pod-t")).read_text().splitlines()
    assert any(json.loads(e)["event"] == "retry" for e in events)


def test_oom_retries_at_once_with_half_the_memory(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"x": {"gpus": 1, "plan": ["oom", "ok"]}}, led)
    t0 = time.time()
    assert drive(make_runner(env, dag, led, pipe(1, backoff=(30, 30, 30)))) == EXIT_OK   # no backoff for an OOM
    assert time.time() - t0 < 25
    assert runs(env)[0]["mem_scale"] == "0.5"
    assert led.ooms(keys["x"]) == 0                                     # cleared once done


def test_steps_beside_a_vllm_server_leave_its_headroom(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"a": {"gpus": 2, "plan": ["ok"]}}, led)
    r = make_runner(env, dag, led, pipe(2))
    r.served_probe = lambda: {0: 200.0}                                 # a live server holds GPU 0
    assert drive(r) == EXIT_OK
    assert float(runs(env)[0]["free_reserve"]) > 0
    (env / "b").mkdir()
    led2 = Ledger(env / "ledger2.sqlite")
    dag2, _ = make_dag(env / "b", {"b": {"gpus": 1, "plan": ["ok"]}}, led2)
    r2 = make_runner(env / "b", dag2, led2, pipe(1))
    r2.served_probe = lambda: {}
    assert drive(r2) == EXIT_OK
    assert runs(env / "b")[0]["free_reserve"] is None                    # no server: nothing reserved


def test_second_oom_widens_the_layout(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"x": {"gpus": 1, "plan": ["oom", "oom", "ok"]}}, led)
    assert drive(make_runner(env, dag, led, pipe(2))) == EXIT_OK
    run = runs(env)[0]
    assert run["gpus"] == "0,1" and run["mem_scale"] == "1.0"
    assert [e["detail"]["gpus"] for e in led.events(keys["x"]) if e["event"] == "oom_widen"] == [2]
    assert led.layout(keys["x"]) is None


def test_oom_with_nothing_left_to_change_fails(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"x": {"gpus": 1, "plan": ["oom"]}}, led)
    assert drive(make_runner(env, dag, led, pipe(1, retries=5, backoff=(0,) * 5))) == EXIT_FAILED
    row = led.row(keys["x"])
    assert row["attempt"] == 3 and "needs a bigger pod" in row["error"]


def test_fresh_retries_forget_the_oom_state(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"x": {"gpus": 1}}, led)
    led.mark(keys["x"], "failed", attempt=3)
    led.add_oom(keys["x"])
    led.set_layout(keys["x"], 8, 8)                                     # widened on a bigger pod
    assert drive(make_runner(env, dag, led, pipe(1))) == EXIT_OK
    assert runs(env)[0]["mem_scale"] == "1.0" and led.layout(keys["x"]) is None


def test_served_steps_widen_as_a_layer_split() -> None:
    import types

    from kvt.pipeline.runner import launch_res, served, wider

    node = types.SimpleNamespace(spec=types.SimpleNamespace(args={"backend": "vllm:srv"}),
                                 res=Resources(gpus=1, cpu_threads=8, host_ram_gb=32.0))
    assert served(node) and not served(types.SimpleNamespace(spec=types.SimpleNamespace(args={"backend": "hf"})))
    r = launch_res(node, (2, 2))                                   # an OOM-widened TP layout from an older runner
    assert (r.gpus, r.tp) == (2, 1)
    assert (wider(r, 4).gpus, wider(r, 4).tp) == (4, 1)              # widens again as a layer split


def test_wider() -> None:
    from kvt.pipeline.runner import wider

    r = Resources(gpus=1, cpu_threads=8, host_ram_gb=32.0)
    assert (wider(r, 4).gpus, wider(r, 4).tp) == (2, 1)                       # a layer split
    assert wider(r, 4, tp_ok=lambda n: True).tp == 2                          # tensor parallel when it splits
    assert wider(r, 1) is None
    tp2 = Resources(gpus=2, cpu_threads=16, host_ram_gb=64.0, tp=2)
    assert (wider(tp2, 4, tp_ok=lambda n: True).gpus, wider(tp2, 4, tp_ok=lambda n: True).tp) == (4, 4)
    assert wider(tp2, 3, tp_ok=lambda n: True) is None and wider(tp2, 4) is None


def moldable(*widths: int, tp: bool = False) -> Resources:
    """A fit that may launch at each of ``widths`` GPUs (layer splits unless ``tp``: no torchrun for fake steps)."""
    alts = tuple(Resources(gpus=w, cpu_threads=2, host_ram_gb=1.0, tp=w if tp else 1) for w in widths)
    return dataclasses.replace(alts[-1], layouts=alts)


def starts(led: Ledger, k: StepKey) -> list[list[int]]:
    return [e["detail"]["gpus"] for e in led.events(k) if e["event"] == "start"]


def test_moldable_fit_starts_narrower_beside_a_running_step(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    steps = {"stats_a": {"gpus": 1, "sleep": 1.0}, "fit_b": {"kind": "fit", "res": moldable(2, 4), "sleep": 2.5},
             "fit_a": {"kind": "fit", "res": moldable(2, 4), "deps": ["stats_a"], "sleep": 0.2}}
    dag, keys = make_dag(env, steps, led)
    assert drive(make_runner(env, dag, led, pipe(4))) == EXIT_OK
    rs = {r["key"]: r for r in runs(env)}
    a, b, s = rs[str(keys["fit_a"])], rs[str(keys["fit_b"])], rs[str(keys["stats_a"])]
    assert s["gpus"] == "0" and b["gpus"] == "2,3" and b["t0"] < s["t1"]      # not held back for a 4-GPU launch
    assert a["gpus"] == "0,1" and a["t0"] < b["t1"]                           # the other pair beside it
    assert [e["detail"] for e in led.events(keys["fit_b"]) if e["event"] == "mold"] == [{"gpus": 2, "tp": 1}]
    assert led.layout(keys["fit_b"]) is None                                  # cleared once done


def test_moldable_fit_alone_takes_the_widest(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"fit": {"kind": "fit", "res": moldable(2, 4)}}, led)
    assert drive(make_runner(env, dag, led, pipe(4))) == EXIT_OK
    assert runs(env)[0]["gpus"] == "0,1,2,3"


def test_two_moldable_fits_split_the_gpus(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    steps = {n: {"kind": "fit", "res": moldable(2, 4), "sleep": 0.5} for n in ("x", "y")}
    dag, keys = make_dag(env, steps, led)
    assert drive(make_runner(env, dag, led, pipe(4))) == EXIT_OK
    rs = runs(env)
    assert sorted(r["gpus"] for r in rs) == ["0,1", "2,3"]
    assert max(r["t0"] for r in rs) < min(r["t1"] for r in rs)                # side by side


def test_pinned_fit_is_not_molded(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    pinned = Resources(gpus=4, cpu_threads=2, host_ram_gb=1.0)
    dag, keys = make_dag(env, {"stats": {"gpus": 1, "sleep": 0.5}, "fit": {"kind": "fit", "res": pinned}}, led)
    assert drive(make_runner(env, dag, led, pipe(4))) == EXIT_OK
    rs = {r["key"]: r for r in runs(env)}
    f, s = rs[str(keys["fit"])], rs[str(keys["stats"])]
    assert f["gpus"] == "0,1,2,3" and (f["t0"] >= s["t1"] or s["t0"] >= f["t1"])
    assert not [e for e in led.events(keys["fit"]) if e["event"] == "mold"]


def test_a_step_feeding_a_moldable_fit_claims_a_share(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    steps = {"fit_x": {"kind": "fit", "res": moldable(2, 4), "sleep": 0.2}, "stats_y": {"gpus": 1, "sleep": 0.2},
             "fit_y": {"kind": "fit", "res": moldable(2, 4), "deps": ["stats_y"]}, "ev": {"gpus": 1}}
    dag, keys = make_dag(env, steps, led)
    r = make_runner(env, dag, led, pipe(4))
    seen: list[set[StepKey]] = []
    pick = r.sched.pick
    r.sched.pick = lambda ready, claims=(): seen.append(set(claims)) or pick(ready, claims)   # type: ignore[method-assign]
    assert drive(r) == EXIT_OK
    assert seen[0] == {keys["stats_y"]}                                        # not the eval: it feeds no fit
    rs = {x["key"]: x for x in runs(env)}
    assert rs[str(keys["fit_x"])]["gpus"] in ("0,1", "2,3")                   # TP2, not all four


def test_adopted_moldable_fit_keeps_the_layout_it_holds(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"fit": {"kind": "fit", "res": moldable(2, 4), "sleep": 0.5}}, led)
    k = keys["fit"]
    child = subprocess.Popen([sys.executable, str(FAKE), "step", str(k), str(env)], cwd=REPO,
                             start_new_session=True)
    led.mark(k, "running", attempt=1, pid=child.pid, pgid=child.pid, gpus=[0, 1], heartbeat=time.time())
    r = make_runner(env, dag, led, pipe(4))
    r.start()
    assert r.sched.placed[k].res.gpus == 2 and r.wide[k] == (2, 1) and led.layout(k) == (2, 1)
    child.kill()
    child.wait()


def test_resume_state_pins_the_world_that_wrote_it(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"fit": {"kind": "fit", "res": moldable(2, 4, tp=True), "resume": ["resume/x/job"]}},
                         led)
    r = make_runner(env, dag, led, pipe(4))
    r.start()
    k = keys["fit"]
    assert r._offer(k).layouts and r._offer(k).gpus == 4                         # no resume state: moldable
    slot = paths.hot("resume/x/job") / "stage2@rank1of2" / "A"
    slot.mkdir(parents=True)
    (slot / "SLOT.json").write_text("{}")
    got = r._offer(k)
    assert (got.gpus, got.tp, got.layouts) == (2, 2, ())                         # per-rank state at world 2
    r.wide[k] = (4, 4)                                                         # an OOM-widened layout wins
    assert (r._offer(k).gpus, r._offer(k).layouts) == (4, ())


def test_molded_fit_keeps_its_layout_and_widens_from_it(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    steps = {"x": {"kind": "fit", "res": moldable(2, 4), "plan": ["oom", "oom", "ok"], "sleep": 0.2},
             "y": {"kind": "fit", "res": moldable(2, 4), "sleep": 1.5}}
    dag, keys = make_dag(env, steps, led)
    assert drive(make_runner(env, dag, led, pipe(4))) == EXIT_OK
    assert [len(g) for g in starts(led, keys["x"])] == [2, 2, 4]               # same width after an OOM, then wider
    assert [e["detail"]["gpus"] for e in led.events(keys["x"]) if e["event"] == "oom_widen"] == [4]
    assert {r["key"]: r["mem_scale"] for r in runs(env)}[str(keys["x"])] == "1.0"


def test_exhausted_retries_fail_and_block_descendants(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    steps = {"a": {"plan": ["crash"]}, "b": {"deps": ["a"]}, "c": {"deps": ["b"]}, "z": {}}
    dag, keys = make_dag(env, steps, led)
    assert drive(make_runner(env, dag, led, pipe(1, retries=2, backoff=(0, 0)))) == EXIT_FAILED
    assert led.row(keys["a"])["status"] == "failed" and led.row(keys["a"])["attempt"] == 3
    assert led.row(keys["b"])["status"] == "blocked" and led.row(keys["c"])["status"] == "blocked"
    assert led.row(keys["z"])["status"] == "done"
    assert [r["key"] for r in runs(env)] == [str(keys["z"])]


def test_plot_draws_over_failed_deps_and_redraws_after_restart(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    steps = {"a": {"plan": ["crash"]}, "b": {"deps": ["a"]}, "z": {}, "p": {"kind": "plot", "deps": ["b", "z"]}}
    dag, keys = make_dag(env, steps, led)
    assert drive(make_runner(env, dag, led, pipe(1, retries=0, backoff=()))) == EXIT_FAILED
    assert led.row(keys["b"])["status"] == "blocked" and led.row(keys["p"])["status"] == "done"
    (env / f"{keys['a']}.json").write_text((env / f"{keys['a']}.json").read_text().replace('"crash"', '"ok"'))
    assert drive(make_runner(env, dag, led, pipe(1, retries=0, backoff=()))) == EXIT_OK   # the plot redraws last
    assert [r["key"] for r in runs(env)][-3:] == [str(keys["a"]), str(keys["b"]), str(keys["p"])]


def test_exit_zero_without_outputs_is_a_failure(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"x": {"plan": ["incomplete", "ok"]}}, led)
    assert drive(make_runner(env, dag, led, pipe(1))) == EXIT_OK
    retry = [e for e in led.events(keys["x"]) if e["event"] == "retry"]
    assert "done() is false" in retry[0]["detail"]["error"]


def test_backoff_delays_the_retry(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"x": {"plan": ["crash", "ok"]}}, led)
    t0 = time.time()
    assert drive(make_runner(env, dag, led, pipe(1, retries=1, backoff=(1,)))) == EXIT_OK
    assert time.time() - t0 >= 1.0


def test_idempotent_restart_runs_nothing(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    steps = {"a": {"gpus": 1}, "b": {"deps": ["a"]}}
    dag, keys = make_dag(env, steps, led)
    assert drive(make_runner(env, dag, led, pipe(2))) == EXIT_OK
    assert len(runs(env)) == 2
    led2 = Ledger(env / "ledger.sqlite")
    assert drive(make_runner(env, dag, led2, pipe(2))) == EXIT_OK
    assert len(runs(env)) == 2
    # done() is authoritative: a fresh ledger (new pod) with the outputs present runs nothing either
    led3 = Ledger(env / "fresh.sqlite")
    assert drive(make_runner(env, dag, led3, pipe(2))) == EXIT_OK
    assert len(runs(env)) == 2
    # and a "done" row whose output vanished is re-run
    (env / "done" / str(keys["b"])).unlink()
    assert drive(make_runner(env, dag, led3, pipe(2))) == EXIT_OK
    assert [r["key"] for r in runs(env)][-1] == str(keys["b"])


def test_dependency_of_done_consumers_is_skipped(env: Path) -> None:
    """A fresh pod restored a finished map but not its stats: the stats step (every consumer done) never runs, a
    needed sink still runs after its done dependency, and the run exits OK."""
    led = Ledger(env / "ledger.sqlite")
    steps = {"stats": {"gpus": 1, "kind": "stats"}, "fit": {"deps": ["stats"], "kind": "fit"},
             "eval": {"deps": ["fit"], "kind": "eval"}}
    dag, keys = make_dag(env, steps, led)
    (env / "done").mkdir(exist_ok=True)
    (env / "done" / str(keys["fit"])).touch()
    assert drive(make_runner(env, dag, led, pipe(2))) == EXIT_OK
    assert [r["key"] for r in runs(env)] == [str(keys["eval"])]


BASE = ("resume/s1/job/stage1_map.safetensors", "resume/s1/job/stage1_record.json")


def stats_fit_eval(env: Path, led: Ledger, fit_plan: list[str] | None = None) -> tuple[Dag, dict[str, StepKey]]:
    steps = {"stats": {"gpus": 1, "kind": "stats"},
             "fit": {"deps": ["stats"], "kind": "fit", "base": BASE, "plan": fit_plan or ["ok"]},
             "eval": {"deps": ["fit"], "kind": "eval"}}
    return make_dag(env, steps, led)


def put_base(record: str = '{"digest": "abc"}', base: bool = True) -> None:
    for rel, data in zip(BASE, (b"map" if base else None, record), strict=True):
        if data is not None:
            paths.hot(rel).parent.mkdir(parents=True, exist_ok=True)
            paths.hot(rel).write_bytes(data if isinstance(data, bytes) else data.encode())


def test_stats_skipped_when_the_fit_restores_stage1(env: Path) -> None:
    """A not-done fit whose stage-1 base (map + record) is on hot needs no stats: the stats step never runs."""
    led = Ledger(env / "ledger.sqlite")
    dag, keys = stats_fit_eval(env, led)
    put_base()
    assert drive(make_runner(env, dag, led, pipe(2))) == EXIT_OK
    assert [r["key"] for r in runs(env)] == [str(keys["fit"]), str(keys["eval"])]
    assert "skipped" in [e["event"] for e in led.events(keys["stats"])]


@pytest.mark.parametrize("record,base", [(None, True), ("{not json", True), ('{"digest": "abc"}', False),
                                         ("{}", True)])
def test_stats_run_without_a_usable_stage1_base(env: Path, record: str | None, base: bool) -> None:
    led = Ledger(env / "ledger.sqlite")
    dag, keys = stats_fit_eval(env, led)
    if record is not None:
        put_base(record, base)
    assert drive(make_runner(env, dag, led, pipe(2))) == EXIT_OK
    assert [r["key"] for r in runs(env)] == [str(keys[n]) for n in ("stats", "fit", "eval")]


BASE_B = ("resume/s1b/job/stage1_map.safetensors", "resume/s1b/job/stage1_record.json")


@pytest.mark.parametrize("both", [True, False])
def test_sibling_fits_skip_shared_stats_only_if_both_restore(env: Path, both: bool) -> None:
    """Two fits on one stats step: the stats are skipped only when both fits' stage-1 bases are on hot."""
    led = Ledger(env / "ledger.sqlite")
    steps = {"stats": {"gpus": 1, "kind": "stats"},
             "fitA": {"deps": ["stats"], "kind": "fit", "base": BASE},
             "fitB": {"deps": ["stats"], "kind": "fit", "base": BASE_B},
             "evalA": {"deps": ["fitA"], "kind": "eval"}, "evalB": {"deps": ["fitB"], "kind": "eval"}}
    dag, keys = make_dag(env, steps, led)
    put_base()
    if both:
        for rel, data in zip(BASE_B, (b"map", b'{"digest": "def"}'), strict=True):
            paths.hot(rel).parent.mkdir(parents=True, exist_ok=True)
            paths.hot(rel).write_bytes(data)
    assert drive(make_runner(env, dag, led, pipe(2))) == EXIT_OK
    ran = {x["key"] for x in runs(env)}
    assert (str(keys["stats"]) in ran) is not both
    assert {str(keys[n]) for n in ("fitA", "fitB", "evalA", "evalB")} <= ran


def test_fit_that_loses_its_stage1_base_replans_its_skipped_stats(env: Path) -> None:
    """The base looked usable at start but the fit could not restore it (it drops the record and fails): the runner
    sets the skipped stats pending, runs them, then the fit."""
    led = Ledger(env / "ledger.sqlite")
    dag, keys = stats_fit_eval(env, led, fit_plan=["crash", "ok"])
    put_base()
    r = make_runner(env, dag, led, pipe(2))
    r.start()
    assert led.row(keys["stats"])["status"] == "done"
    paths.hot(BASE[1]).unlink()                                       # what kvt.fit.fit does with an unusable base
    t0 = time.time()
    while r.tick():
        assert time.time() - t0 < 60, "runner did not finish"
        time.sleep(0.02)
    assert r.exit_code() == EXIT_OK
    assert [x["key"] for x in runs(env)] == [str(keys[n]) for n in ("stats", "fit", "eval")]
    assert [e["event"] for e in led.events(keys["stats"])].count("replan") == 1
    assert "requeue" in [e["event"] for e in led.events(keys["fit"])]


def test_fit_failure_with_a_usable_base_does_not_replan_stats(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    dag, keys = stats_fit_eval(env, led, fit_plan=["crash", "ok"])
    put_base()
    assert drive(make_runner(env, dag, led, pipe(2))) == EXIT_OK
    assert [x["key"] for x in runs(env)] == [str(keys["fit"]), str(keys["eval"])]
    assert "replan" not in [e["event"] for e in led.events(keys["stats"])]


def test_dead_pid_lease_is_requeued(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"x": {"gpus": 1}}, led)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    led.mark(keys["x"], "running", attempt=1, pid=dead.pid, pgid=dead.pid, gpus=[0], heartbeat=time.time())
    assert drive(make_runner(env, dag, led, pipe(1))) == EXIT_OK
    assert [e["event"] for e in led.events(keys["x"])][:2] == ["requeue", "start"]
    assert len(runs(env)) == 1


def test_stale_heartbeat_of_a_foreign_pid_is_requeued(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"x": {}}, led)
    led.mark(keys["x"], "running", attempt=1, pid=os.getpid(), pgid=os.getpid(), gpus=[], heartbeat=time.time() - 600)
    assert drive(make_runner(env, dag, led, pipe(1))) == EXIT_OK
    assert "requeue" in [e["event"] for e in led.events(keys["x"])]


def test_live_step_of_a_previous_runner_is_adopted(env: Path) -> None:
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"x": {"gpus": 1, "sleep": 0.5}, "y": {"gpus": 1, "deps": ["x"]}}, led)
    k = keys["x"]
    child = subprocess.Popen([sys.executable, str(FAKE), "step", str(k), str(env)], cwd=REPO,
                             start_new_session=True)
    led.mark(k, "running", attempt=1, pid=child.pid, pgid=child.pid, gpus=[0], heartbeat=time.time())
    r = make_runner(env, dag, led, pipe(1))
    r.start()
    assert k in r.children and r.sched.busy() == {0}
    t0 = time.time()
    while r.tick():
        assert time.time() - t0 < 30
        time.sleep(0.02)
    child.wait()
    assert r.exit_code() == EXIT_OK
    assert [x["key"] for x in runs(env)] == [str(k), str(keys["y"])]          # x ran once (adopted, not relaunched)
    assert "adopt" in [e["event"] for e in led.events(k)]


def test_pause_stops_and_is_not_retried(env: Path) -> None:
    led = Ledger(paths.ledger_path())
    dag, keys = make_dag(env, {"x": {"plan": ["wait"]}, "y": {"deps": ["x"]}}, led)
    r = make_runner(env, dag, led, pipe(1))
    r.start()
    t0 = time.time()
    while keys["x"] not in r.children:
        r.tick()
        assert time.time() - t0 < 10
    time.sleep(0.3)
    assert runner_mod.stop("*", mode="pause") == 0
    while r.tick():
        assert time.time() - t0 < 30
        time.sleep(0.02)
    assert led.row(keys["x"])["status"] == "paused"
    assert r.exit_code() == EXIT_STOPPED
    # the next run resumes it (fresh retries) and finishes
    (env / f"{keys['x']}.json").write_text(json.dumps({"plan": ["ok"]}))
    assert drive(make_runner(env, dag, Ledger(paths.ledger_path()), pipe(1))) == EXIT_OK


def test_writer_loss_stops_launches(env: Path) -> None:
    from kvt.store.writer import WriterHeld

    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"a": {}, "b": {"deps": ["a"]}}, led)
    p = pipe(1)
    events: list[str] = []

    def hb(pod: str) -> None:
        raise WriterHeld("taken over")

    io = IoWorker(RULES, "pod-a", events=lambda e, d: events.append(e), push_fn=lambda *a, **k: None,
                  heartbeat_fn=hb)
    r = make_runner(env, dag, led, p, io=io)
    r.start()
    io.request_push()
    io.step()                       # heartbeat before the push fails -> lost
    assert io.lost is not None and events == ["writer_lost"]
    assert not r.tick()
    assert r.exit_code() == EXIT_WRITER
    assert runs(env) == []


def test_io_worker_survives_full_disk() -> None:
    """A push that fails with ENOSPC while the ledger cannot record the failure either (full disk) leaves the I/O
    thread alive; the next round pushes again (round 3 breaker: the kvt-io thread died)."""
    import sqlite3

    calls: list[str] = []

    def push(rel: object, resume: str) -> None:
        calls.append(resume)
        raise OSError(28, "No space left on device")

    def events(e: str, d: object) -> None:
        raise sqlite3.OperationalError("unable to open database file")

    io = IoWorker(RULES, "pod", events=events, push_fn=push, heartbeat_fn=lambda pod: None, poll_s=0.01)
    io.request_push()
    io.start()
    time.sleep(0.2)
    io.request_push()
    time.sleep(0.2)
    assert io._thread.is_alive() and len(calls) >= 2
    io.close(final_push=False)


def test_io_worker_cadence() -> None:
    """Files every push_every_s and on request; resume slots only on a resume request and in the final push;
    each refused relpath is reported once."""
    from kvt.store.sync import SyncReport

    now = [1000.0]
    calls: list[bool] = []
    events: list[tuple[str, dict]] = []

    def push(rel: object, resume: bool) -> SyncReport:
        calls.append(resume)
        return SyncReport(refused=[("maps/x/record.json", "differs")])

    io = IoWorker(RULES, "pod", events=lambda e, d: events.append((e, dict(d))), push_fn=push,
                  heartbeat_fn=lambda pod: None, clock=lambda: now[0])
    io.step()
    assert calls == []
    io.request_push()
    io.step()
    assert calls == [False]
    now[0] += RULES.push_every_s
    io.step()
    io.request_push(resume=True)
    io.request_push()
    io.step()
    assert calls == [False, False, True]
    io.close()
    assert calls[-1] is True
    assert [d["refused"] for e, d in events if e == "push"] == [1]


def test_entry_points_plan_and_status(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    smoke = REPO / "configs" / "pipelines" / "smoke.toml"
    assert runner_mod.run([smoke], plan_only=True, takeover=False, gpus="8x141") == EXIT_OK
    assert capsys.readouterr().out.startswith("pipeline smoke: ")
    assert runner_mod.run([smoke], plan_only=False, takeover=False, gpus="8x141") == runner_mod.EXIT_PLAN   # plan only
    from kvt.pipeline.status import show

    assert show(smoke, as_json=True) == 1        # no runner wrote runs/smoke/status.json


def test_stop_finalize_only_for_training_steps(env: Path) -> None:
    led = Ledger(paths.ledger_path())
    fit, ev = StepKey("fit", "a" * 16), StepKey("eval", "b" * 16)
    led.mark(fit, "running", pid=None)
    led.mark(ev, "running", pid=None)
    assert runner_mod.stop("*-" + "a" * 16, mode="finalize") == 0
    assert led.stop_request(fit) == "finalize"
    assert runner_mod.stop("eval", mode="finalize") == 1                    # matched by kind, but not a training step
    assert led.stop_request(ev) is None
    assert runner_mod.stop("nothing-*", mode="pause") == 1


def test_planned_and_step_context(env: Path) -> None:
    """``kvt step`` finds its node whatever the last plan.json says (no digest refusal)."""
    from kvt.pipeline.dag import load_context, plan
    from kvt.store import atomic

    smoke = REPO / "configs" / "pipelines" / "smoke.toml"
    led = Ledger(paths.ledger_path())
    with pytest.raises(LookupError, match="not a step"):
        runner_mod.planned(smoke).node("fit-nope/nope")
    dag = plan(load_context(smoke))
    key = next(k for k in dag.steps if k.kind == "fit")
    frozen = dag.to_json()
    for s in frozen["steps"]:
        if s["key"] == str(key):
            s["digest"] = "0" * 16
    atomic.write_json_atomic(paths.hot(paths.run_plan_rel("smoke")), frozen)
    p = runner_mod.planned(smoke)
    node, ctx = p.node(str(key)), p.ctx
    assert node.key == key and ctx.pipeline.name == "smoke"
    assert runner_mod.run([smoke], plan_only=True, takeover=False, gpus="8x141") == EXIT_OK   # --plan: the diff only
    led.mark(key, "running", attempt=2)
    sc = runner_mod.step_context(node, ctx, led)
    assert sc.attempt == 2 and sc.gpus == tuple(range(node.res.gpus))
    led.set_layout(key, 3, 1)
    assert runner_mod.step_context(node, ctx, led).gpus == (0, 1, 2)
    assert sc.hot == Path(os.environ[paths.ENV_HOT])


def _fake_run(monkeypatch: pytest.MonkeyPatch, pod: object) -> tuple[dict[str, object], list[tuple]]:
    """Stub the runner, I/O thread, probe and claims of ``runner.run``; returns (Runner kwargs, claim calls)."""
    from kvt.pipeline.dag import load_context
    from kvt.store import writer

    got: dict[str, object] = {}
    claims: list[tuple] = []

    class FakeRunner:
        def __init__(self, dag: object, *a: object, **k: object) -> None:
            if isinstance(dag, Dag):
                got.update(dag=dag, **k)

        def start(self) -> None: ...

        def loop(self) -> int:
            return EXIT_OK

    monkeypatch.setattr(runner_mod, "load_context", lambda path, gpus=None: load_context(path, gpus=pod))
    monkeypatch.setattr(runner_mod.sync, "probe", lambda: None)
    monkeypatch.setattr(writer, "claim", lambda *a, **k: claims.append((a, k)))
    monkeypatch.setattr(writer, "release", lambda *a, **k: None)
    monkeypatch.setattr(runner_mod, "Runner", FakeRunner)
    monkeypatch.setattr(runner_mod, "IoWorker", FakeRunner)
    return got, claims


def test_run_writes_the_plan_and_steps_read_a_config_snapshot(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A changed plan runs, plan.json is the full current plan, and step processes get the configs
    snapshot (pipeline path + ``KVT_CONFIGS``) on which they plan the runner's exact step keys and digests."""
    from kvt.models.placement import Gpus
    from kvt.pipeline.dag import load_context, plan
    from kvt.store import atomic

    smoke = REPO / "configs" / "pipelines" / "smoke.toml"
    pod = Gpus.parse("8x141")
    full = plan(load_context(smoke, gpus=pod))
    stale = full.to_json()
    stale["steps"] = stale["steps"][1:]
    plan_path = paths.hot(paths.run_plan_rel("smoke"))
    atomic.write_json_atomic(plan_path, stale)
    got, _ = _fake_run(monkeypatch, pod)
    assert runner_mod.run([smoke], plan_only=False, takeover=False, kinds=("fit",), restore=False) == EXIT_OK
    assert json.loads(plan_path.read_text()) == json.loads(json.dumps(full.to_json()))   # the full plan, not --only
    assert {k.kind for k in got["dag"].steps} >= {"fit"} and "plot" not in {k.kind for k in got["dag"].steps}
    snap = Path(got["env"][paths.ENV_CONFIGS])
    assert snap.parent == paths.hot_only() / "configs" and (snap / "globals.toml").is_file()
    key = next(k for k in full.steps if k.kind == "fit")
    argv = got["command"](key)
    assert argv[argv.index("--pipeline") + 1] == str(snap / "pipelines" / "smoke.toml")
    monkeypatch.setenv(paths.ENV_CONFIGS, str(snap))
    p = runner_mod.planned(snap / "pipelines" / "smoke.toml", pod)
    assert {str(k): n.digest for k, n in p.dag.steps.items()} == {str(k): n.digest for k, n in full.steps.items()}
    monkeypatch.delenv(paths.ENV_CONFIGS)
    assert runner_mod.run([smoke], plan_only=False, takeover=False, kinds=("fit",), restore=False) == EXIT_OK
    assert Path(got["env"][paths.ENV_CONFIGS]) == snap                  # same configs: the same snapshot


def test_one_runner_runs_several_pipelines(env: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``kvt run A B``: one union DAG (shared step keys once, owned by A), a claim per pipeline naming its siblings,
    plan.json per pipeline; two pipelines with the same plot name are refused."""
    import shutil

    from kvt.models.placement import Gpus

    cfg = tmp_path / "cfg"
    shutil.copytree(REPO / "configs", cfg)
    text = (cfg / "pipelines" / "smoke.toml").read_text()
    first_job = text[:text.index("[[jobs]]", text.index("[[jobs]]") + 1)]
    (cfg / "pipelines" / "mini.toml").write_text("plots = []\n" + first_job)
    (cfg / "pipelines" / "twin.toml").write_text(text)
    pod = Gpus.parse("8x141")
    got, claims = _fake_run(monkeypatch, pod)
    a, b = cfg / "pipelines" / "smoke.toml", cfg / "pipelines" / "mini.toml"
    assert runner_mod.run([a, b], plan_only=False, takeover=False, restore=False) == EXIT_OK
    members = got["members"]
    assert [m.pipeline.name for m in members] == ["smoke", "mini"]
    assert set(members[1].dag.steps) <= set(members[0].dag.steps) == set(got["dag"].steps)
    assert [c[0][0] for c in claims] == ["smoke", "mini"] and claims[1][1]["siblings"] == ["smoke", "mini"]
    for name in ("smoke", "mini"):
        assert paths.hot(paths.run_plan_rel(name)).is_file()
    key = next(k for k in members[1].dag.steps if k.kind == "fit")
    argv = members[0].command(key)
    assert argv[argv.index("--pipeline") + 1].endswith("/pipelines/smoke.toml")
    assert runner_mod.run([a, cfg / "pipelines" / "twin.toml"], plan_only=False, takeover=False,
                          restore=False) == runner_mod.EXIT_PLAN


def test_runner_lock_one_runner_per_pod(env: Path) -> None:
    with runner_mod.runner_lock() as got:
        assert got and runner_mod.lock_holder() == str(os.getpid())
        with runner_mod.runner_lock() as again:
            assert not again
    assert runner_mod.lock_holder() is None


def test_failure_classes(env: Path) -> None:
    """A deterministic error fails at once (no backoff), the same error twice fails, a signal kill is retried."""
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"v": {"plan": ["valueerror", "ok"]}, "s": {"plan": ["same", "same", "ok"]},
                               "k": {"plan": ["killed", "ok"]}}, led)
    t0 = time.time()
    assert drive(make_runner(env, dag, led, pipe(1, backoff=(0, 0, 0)))) == EXIT_FAILED
    v, s = led.row(keys["v"]), led.row(keys["s"])
    assert v["status"] == "failed" and v["attempt"] == 1 and "ValueError: bad config" in v["error"]
    assert s["status"] == "failed" and s["attempt"] == 2 and "same error twice" in s["error"]
    assert led.row(keys["k"])["status"] == "done" and led.row(keys["k"])["attempt"] == 2
    assert time.time() - t0 < 30


def test_error_line_and_failure_kind() -> None:
    tail = ("x: failed:\nTraceback\n[rank1]: ValueError: first\nfit-a/b: failed:\nTraceback\n"
            "[rank0]: kvt.config.schema.ConfigError: bad\ntorch.distributed.elastic.multiprocessing.errors."
            "ChildFailedError: \n")
    assert runner_mod.error_line(tail) == "[rank0]: kvt.config.schema.ConfigError: bad"
    assert runner_mod.error_line(tail, StepKey.parse("x-y")) == "[rank0]: kvt.config.schema.ConfigError: bad"
    assert runner_mod.error_line("Traceback: boom\n") == ""
    assert runner_mod.failure_kind(1, "kvt.config.schema.ConfigError: bad") == "deterministic"
    assert runner_mod.failure_kind(1, "RuntimeError: NCCL error: unhandled system error") == "transient"
    assert runner_mod.failure_kind(-9, "") == "transient" and runner_mod.failure_kind(137, "") == "transient"
    assert runner_mod.failure_kind(1, "RuntimeError: boom") == "unknown"
    assert runner_mod.failure_kind(0, "") == "transient"      # incomplete outputs: never "same error twice"


def test_sigterm_pauses_steps_and_kills_what_ignores_it(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner_mod, "KILL_AFTER_S", 1.0)
    led = Ledger(paths.ledger_path())
    dag, keys = make_dag(env, {"w": {"plan": ["wait"]}, "h": {"plan": ["hang"]}, "y": {"deps": ["w"]}}, led)
    r = make_runner(env, dag, led, pipe(2))
    r.start()
    t0 = time.time()
    while not {keys["w"], keys["h"]} <= set(r.children):
        r.tick()
        assert time.time() - t0 < 10
    time.sleep(0.3)
    r.term_requested = True
    while r.tick():
        assert time.time() - t0 < 20
        time.sleep(0.02)
    assert led.row(keys["w"])["status"] == "paused" and led.row(keys["h"])["status"] == "paused"
    assert r.exit_code() == EXIT_STOPPED and runs(env) == []


def test_second_signal_kills_at_once(env: Path) -> None:
    led = Ledger(paths.ledger_path())
    dag, keys = make_dag(env, {"h": {"plan": ["hang"]}}, led)
    r = make_runner(env, dag, led, pipe(1))
    r.start()
    t0 = time.time()
    while keys["h"] not in r.children:
        r.tick()
    time.sleep(0.3)
    r.on_signal()
    r.tick()
    r.on_signal()
    while r.tick():
        assert time.time() - t0 < 10
        time.sleep(0.02)
    assert led.row(keys["h"])["status"] == "paused"


def test_up_refuses_a_live_runner_and_reports_an_early_exit(env: Path, tmp_path: Path,
                                                           capsys: pytest.CaptureFixture[str]) -> None:
    with runner_mod.runner_lock():
        assert runner_mod.up([tmp_path / "x.toml"]) == runner_mod.EXIT_PLAN
    assert "already alive" in capsys.readouterr().err
    assert runner_mod.up([tmp_path / "missing.toml"], wait_s=60) != EXIT_OK
    assert "before starting" in capsys.readouterr().err


def test_stop_by_pipeline_stops_the_runner(env: Path) -> None:
    led = Ledger(paths.ledger_path())
    led.set_meta("pipeline", "smoke")
    assert runner_mod.stop(str(REPO / "configs" / "pipelines" / "smoke.toml"), mode="pause") == 0
    assert led.meta(runner_mod.RUNNER_STOP) == "pause"


def test_visible_devices_maps_through_the_runners_list() -> None:
    """A runner started with CUDA_VISIBLE_DEVICES=2,3 plans on devices 0..1; its steps must land on 2,3 (two runners
    side by side on one pod), not on physical 0,1."""
    assert visible_devices((0, 1), "2,3") == "2,3"
    assert visible_devices((1,), " 2 , 3 ") == "3"
    assert visible_devices((0,), "GPU-aaaa,GPU-bbbb") == "GPU-aaaa"
    assert visible_devices((0, 1), None) == "0,1"          # unset: every device visible, indices are physical
    assert visible_devices((0, 1), "") == "0,1"            # nothing visible (a CPU host planning a described pod)
    assert visible_devices((0, 1, 2), "4,5") == "0,1,2"    # a --gpus description beyond what is visible
    assert visible_devices((), "2,3") == ""


def test_steps_land_on_the_runners_own_gpus(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A runner started on physical GPUs 6,7 runs its 1- and 2-GPU steps there, never on 0 / 1."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6,7")
    led = Ledger(env / "ledger.sqlite")
    dag, _ = make_dag(env, {"a": {"gpus": 2, "sleep": 0.1}, "b": {"gpus": 1, "deps": ["a"]}}, led)
    assert drive(make_runner(env, dag, led, pipe(2))) == EXIT_OK
    got = sorted((r["gpus"] for r in runs(env)), key=len)
    assert got[1] == "6,7" and got[0] in ("6", "7")


def test_openrouter_evals_of_one_endpoint_share_a_process() -> None:
    """A 0-GPU OpenRouter native has an arm signature (it joins a launched process of its endpoint); a scorer does
    not."""
    def node(kind: str, name: str, tokens: dict[str, int]) -> Node:
        spec = StepSpec(kind=kind, phase="screen", out=name, extent={},   # type: ignore[arg-type]
                        args={"model": "m", "arm": "native", "backend": "openrouter:ep", "pair": "p"})
        return Node(key=StepKey(kind, name), deps=(), phase="screen", spec=spec,   # type: ignore[arg-type]
                    res=Resources(gpus=0, cpu_threads=2, host_ram_gb=4.0, tokens=tokens), label=name)

    a, b = (node("native", f"m/ep/native/{e}/eval/screen", {"openrouter:ep": 1}) for e in ("x", "y"))
    assert runner_mod.arm_signature(a) == runner_mod.arm_signature(b) is not None
    assert runner_mod.arm_signature(node("score", "s", {})) is None


def test_gpus_marked_foreign_are_probed_again(env: Path) -> None:
    """Every GPU marked foreign once (e.g. memory still freeing after a kill) is re-probed, so steps still launch."""
    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"x": {"gpus": 1}}, led)
    r = make_runner(env, dag, led, pipe(2))
    calls = []

    def probe(n: int, visible: str | None) -> dict[int, float]:
        calls.append(n)
        return {0: 100.0, 1: 100.0} if len(calls) == 1 else {0: 0.0, 1: 0.0}

    r.gpu_probe = probe
    assert drive(r) == EXIT_OK and len(calls) >= 2 and led.row(keys["x"])["status"] == "done"


def test_declared_served_gpu_memory() -> None:
    assert runner_mod._declared_served_gb(None) == {}
    assert runner_mod._declared_served_gb("0:30.5,1:4,0:1.5") == {0: 32.0, 1: 4.0}
    with pytest.raises(ValueError, match="gpu:GB"):
        runner_mod._declared_served_gb("0")
    with pytest.raises(ValueError, match="non-negative"):
        runner_mod._declared_served_gb("0:-1")


def test_steps_sized_without_item_lengths_are_planned_again_after_the_restore(env: Path,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh pod plans before the restore brings the eval data and token tables: those eval sizes are not kept;
    plan.json and the runner get a plan made after the restore."""
    from kvt.models.placement import Gpus
    from kvt.pipeline import dag as dagmod
    from kvt.store import sync

    smoke = REPO / "configs" / "pipelines" / "smoke.toml"
    pod = Gpus.parse("8x141")
    got, _ = _fake_run(monkeypatch, pod)
    restored: list[bool] = []
    real = dagmod._Builder.eval_tokens

    def eval_tokens(self, spec, arm, n, pair, **k):  # noqa: ANN001, ANN202
        tokens, lay = real(self, spec, arm, n, pair, **k)
        if restored:
            return tokens, lay
        self.issue("warning", "x", f"{dagmod.UNKNOWN_LENGTHS} (FileNotFoundError): sized for 777 tokens")
        return 777, lay

    monkeypatch.setattr(dagmod._Builder, "eval_tokens", eval_tokens)
    monkeypatch.setattr(runner_mod, "restore_token_tables", lambda: None)
    monkeypatch.setattr(runner_mod, "restore_pipeline", lambda dag: restored.append(True) or sync.SyncReport())
    assert runner_mod.run([smoke], plan_only=False, takeover=False) == EXIT_OK
    frozen = json.loads(paths.hot(paths.run_plan_rel("smoke")).read_text())
    sized = [s["args"]["tokens"] for s in frozen["steps"] if "tokens" in s["args"]]
    assert sized and 777 not in sized and restored == [True]
    assert all(n.spec.args.get("tokens") != 777 for n in got["dag"].steps.values())   # type: ignore[attr-defined]


def test_served_evals_of_one_arm_share_one_process() -> None:
    """Eval nodes of a mapped arm decoding on a vLLM server join one process whatever their planned GPUs (one source
    copy, one decode stream), never a process with fewer GPUs than they need; of several placed at once only the
    widest launches. Local-GPU arms still batch by layout."""
    from kvt.pipeline.scheduler import Assignment

    def node(ev: str, gpus: int, backend: str) -> Node:
        spec = StepSpec(kind="eval", phase="screen", out=ev, extent={},   # type: ignore[arg-type]
                        args={"model": "r", "arm": "mapped", "backend": backend, "pair": "p", "eval": ev})
        return Node(key=StepKey("eval", f"p/map/{ev}/{backend}/screen"), deps=(), phase="screen",
                    spec=spec, res=Resources(gpus=gpus, cpu_threads=2, host_ram_gb=4.0),   # type: ignore[arg-type]
                    label=ev)

    def runner(nodes: list[Node]) -> Runner:
        r = Runner.__new__(Runner)
        r.dag = types.SimpleNamespace(steps={n.key: n for n in nodes})   # type: ignore[assignment]
        r.ledger = types.SimpleNamespace(ooms=lambda k: 0)               # type: ignore[assignment]
        r.wide, r.owner = {}, {n.key: types.SimpleNamespace(pipeline=types.SimpleNamespace(name="P")) for n in nodes}
        released: list[StepKey] = []
        r.sched = types.SimpleNamespace(gpus=4, released=released, release=released.append)  # type: ignore[assignment]
        return r

    gsm, longr, zebra = (node(e, g, "vllm:srv") for e, g in (("gsm", 4), ("long", 4), ("zebra", 3)))
    r = runner([gsm, longr, zebra])
    out = r._batches([Assignment(gsm.key, (0, 1, 2, 3), gsm.res)], [longr.key, zebra.key])
    assert out == {gsm.key: [longr.key, zebra.key]}
    out = r._batches([Assignment(zebra.key, (0, 1, 2), zebra.res)], [gsm.key, longr.key])
    assert out == {zebra.key: []}                       # a 3-GPU process cannot hold a 4-GPU node's source
    both = [Assignment(zebra.key, (0, 1, 2), zebra.res), Assignment(gsm.key, (0, 1, 2, 3), gsm.res)]
    assert [a.key for a in r._one_stream(both)] == [gsm.key] and r.sched.released == [zebra.key]
    a4, b3 = node("a", 4, "hf"), node("b", 3, "hf")     # local arms: one process per layout, as before
    r = runner([a4, b3])
    assert r._batches([Assignment(a4.key, (0, 1, 2, 3), a4.res)], [b3.key]) == {a4.key: []}
    assert len(r._one_stream([Assignment(a4.key, (0, 1, 2, 3), a4.res), Assignment(b3.key, (0, 1, 2), b3.res)])) == 2


def test_run_holds_a_lease_while_it_runs_and_removes_it(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``kvt run`` writes ``_hot/LEASE`` (owner from $KVT_OWNER, pipelines, checkout, its pid) once it holds the
    runner lock, hands it to the Runner, and removes it on exit."""
    from kvt.models.placement import Gpus
    from kvt.pipeline import lease

    monkeypatch.setenv(paths.ENV_OWNER, "GLM session")
    got, _ = _fake_run(monkeypatch, Gpus.parse("8x141"))
    seen: dict[str, object] = {}

    class Seen:
        def __init__(self, dag: object, *a: object, **k: object) -> None:
            seen["lease_arg"] = k.get("lease")

        def start(self) -> None: ...

        def loop(self) -> int:
            seen["file"] = lease.read()
            return EXIT_OK

    monkeypatch.setattr(runner_mod, "Runner", Seen)
    smoke = REPO / "configs" / "pipelines" / "smoke.toml"
    assert runner_mod.run([smoke], plan_only=False, takeover=False, kinds=("fit",), restore=False) == EXIT_OK
    f = seen["file"]
    assert f["owner"] == "GLM session" and f["pipelines"] == ["smoke"] and f["pid"] == os.getpid()
    assert f["checkout"] == str(REPO) and f["hot"] == os.environ[paths.ENV_HOT] and seen["lease_arg"] is not None
    assert lease.read() is None and not lease.lease_path().exists()


def test_status_writes_feed_the_lease_and_alert_events(env: Path) -> None:
    """Each status write refreshes the lease's counts; a new alert (a failed step) is one ``alert`` event."""
    from kvt.pipeline.lease import Lease

    led = Ledger(paths.ledger_path())
    dag, keys = make_dag(env, {"x": {"plan": ["valueerror"]}, "y": {}}, led)
    r = make_runner(env, dag, led, pipe(1))
    r.lease = Lease(["fake"])
    assert drive(r) == EXIT_FAILED
    r.write_status(force=True, final=True)
    r.write_status(force=True, final=True)
    assert r.lease.data["counts"] == {"done": 1, "failed": 1}
    lines = [json.loads(x) for x in paths.hot(paths.run_events_rel("fake", "pod-t")).read_text().splitlines()]
    alerts = [e["detail"]["text"] for e in lines if e["event"] == "alert"]
    assert len([a for a in alerts if a.startswith(f"failed {keys['x']}")]) == 1
    assert [e["event"] for e in lines].count("runner_start") == 1


def test_a_broken_lease_never_stops_the_runner(env: Path) -> None:
    """A lease update that raises (and a heartbeat write that raises) is logged; the run and its beats go on."""
    from kvt.pipeline.lease import Lease

    class Broken(Lease):
        def update(self, **fields: object) -> None:
            raise RuntimeError("boom")

    led = Ledger(paths.ledger_path())
    dag, _ = make_dag(env, {"x": {}}, led)
    r = make_runner(env, dag, led, pipe(1))
    r.lease = Broken(["fake"])
    assert drive(r) == EXIT_OK
    r.write_status(force=True, final=True)
    beats: list[float] = []
    lz = Lease(["fake"])

    def write() -> None:
        beats.append(time.time())
        if len(beats) > 1:   # start's own first write goes through; every thread beat raises
            raise ValueError("bad beat")

    lz.write = write   # type: ignore[method-assign]
    lz.start(every_s=0.01)
    time.sleep(0.3)
    lz._halt.set()
    assert len(beats) >= 4


def test_up_removes_its_lease_when_the_runner_dies_before_starting(env: Path, tmp_path: Path) -> None:
    from kvt.pipeline import lease

    assert runner_mod.up([tmp_path / "missing.toml"], wait_s=60) != EXIT_OK
    assert lease.read() is None


def test_lease_remove_only_by_its_pid(env: Path) -> None:
    from kvt.pipeline import lease

    lease.Lease(["p"], pid=12345).write()
    assert not lease.remove(os.getpid()) and lease.read()["pid"] == 12345
    assert lease.remove(12345) and lease.read() is None
