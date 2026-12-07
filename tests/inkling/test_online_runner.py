"""CPU-only queue, ownership, prerequisites and evaluation-budget invariants."""

import json
import time
from types import SimpleNamespace as NS

import pytest

from scripts import inkling_online_runner as r


def ready_tree(tmp_path):
    train, evaluation = tmp_path / "train", tmp_path / "evaluation"
    r.write(train / "status.json", {"stage": "complete"})
    r.write(evaluation / "status.json", {"stage": "complete"})
    r.write(train / "ridge/index.json", {"complete": True, "maps": {str(i): {} for i in range(288)}})
    r.write(train / "eval-release.json", {"all_primary_gpus": True, "released_by": "/root/native_fwd_capture",
                                         "index_sha256": r.file_hash(train / "ridge/index.json")})
    for role, revision in r.PINS.items():
        r.write(train / "gates" / role / "gate.json", {"complete": True, "pass": True, "revision": revision,
                                                       "tp": 1 if role == "mini" else 8})
    return train, evaluation


def test_requires_completed_qa_both_gates_and_exact_checkpoint(tmp_path):
    train, evaluation = tmp_path / "train", tmp_path / "evaluation"
    assert r.prerequisites(train, evaluation)[0] is False
    train, evaluation = ready_tree(tmp_path)
    assert r.prerequisites(train, evaluation)[0] is True
    r.write(evaluation / "status.json", {"stage": "generating"})
    assert r.prerequisites(train, evaluation)[0] is False
    r.write(evaluation / "status.json", {"stage": "complete"})
    gate = train / "gates/mini/gate.json"
    r.write(gate, {**r.read(gate), "pass": False})
    with pytest.raises(ValueError, match="native gate unresolved"):
        r.prerequisites(train, evaluation)


def test_checkpoint_changed_after_release_blocks(tmp_path):
    train, evaluation = ready_tree(tmp_path)
    path = train / "ridge/index.json"
    r.write(path, {**r.read(path), "changed": True})
    with pytest.raises(ValueError, match="release digest"):
        r.prerequisites(train, evaluation)


def test_only_daytime_lengths_three_frozen_ids_and_six_controls(tmp_path):
    items = []
    for n in r.LENGTHS:
        for i in range(3):
            ids = [i] * n
            items.append({"uid": f"{i}-{n}", "boundary": {"input_ids": ids, "input_ids_sha256": r.digest(ids),
                          "native_head_tokens": 0, "native_suffix_tokens": 1, "mapped_context_tokens": n - 1}})
    body = {"format": "inkling-packed-pilot-plan-v1", "kind": "latency", "items": items}
    path = tmp_path / "plan.json"
    r.write(path, {**body, "plan_sha256": r.digest(body)})
    plans = r.plans(path)
    assert list(plans) == list(r.LENGTHS) and sum(len(p["items"]) for p in plans.values()) == 24
    assert len(r.CONTROL_LENGTHS) == 6 and set(r.CONTROL_LENGTHS) <= set(r.LENGTHS)
    assert max(plans) == 262144
    body["items"] = items[:-1]
    r.write(path, {**body, "plan_sha256": r.digest(body)})
    with pytest.raises(ValueError, match="three identical frozen"):
        r.plans(path)


def test_memory_reservations_use_actual_control_rates_and_are_not_fit_claims():
    assert r.memory_budget(1024) == {"mini": 1.0, "small": 1.0}
    assert r.memory_budget(262144)["small"] >= 28.56 * 262145 / 266770
    assert r.failure_kind("CUDA out of memory") == "memory_capacity_failure"
    assert r.failure_kind("checkpoint Mini model/revision differs") == "geometry_or_provenance_blocker"
    assert r.failure_kind("unexpected service instance") == "deployment_or_execution_failure"


def test_never_stop_unowned_container(tmp_path):
    runner = r.Runner.__new__(r.Runner)
    runner.owner = "mine"
    runner.owned = [{"id": "abc", "log": str(tmp_path / "job.log")}]
    runner.inspect = lambda identifier: {"Id": "abc", "Labels": {"inkling.online.owner": "someone-else"}, "State": {"Running": True}}
    runner.command = lambda *args, **kwargs: pytest.fail("must not run stop")
    with pytest.raises(ValueError, match="refusing to stop"):
        runner.stop_owned()


def test_measured_interval_rejects_unowned_gpu_pid():
    runner = r.Runner.__new__(r.Runner)
    runner.owned = [{"id": "owned"}]
    runner.inspect = lambda identifier: {"State": {"Running": True}}
    runner.command = lambda *args, **kwargs: "PID\n100\n101"
    runner.gpu_processes = lambda: ["100, GPU-a, 5000", "101, GPU-b, 5000"]
    assert len(runner.assert_owned_gpu_processes()) == 2
    runner.gpu_processes = lambda: ["999, GPU-a, 5000"]
    with pytest.raises(ValueError, match="unowned GPU"):
        runner.assert_owned_gpu_processes()


def test_reserve_each_native_sample_once_even_after_failure(tmp_path, monkeypatch):
    runner = r.Runner.__new__(r.Runner)
    runner.root, runner.samples = tmp_path, {}
    runner.deadline = time.monotonic() + 60
    runner.owned = [{"id": "mapper"}]
    runner.assert_owned_gpu_processes = lambda: []
    profile = tmp_path / "profiles/n1024-mini4"
    profile.mkdir(parents=True)
    plan = {"items": [{"uid": "frozen", "boundary": {"input_ids": [1, 2]}}]}

    def launch(*args, **kwargs):
        r.write(profile / "smoke/attempt.json", {"uid": "frozen", "arm": "native-small", "status": "error"})
        r.write(profile / "smoke/summary.json", {"attempts": 1, "successful": 0})
        return NS(returncode=0)

    monkeypatch.setattr(r.subprocess, "run", launch)
    with pytest.raises(RuntimeError, match="actual online request failed"):
        runner.measure(profile, plan, "smoke", ["native-small"])
    assert runner.samples["native-small:frozen"]["status"] == "error"
    assert r.read(tmp_path / "sample-ledger.json") == runner.samples
    with pytest.raises(ValueError, match="duplicate evaluation"):
        runner.measure(profile, plan, "retry", ["native-small"])
    assert len(runner.samples) == 1


def test_actual_launch_uses_named_owner_cpu_mapper_and_bounded_models(tmp_path):
    runner = r.Runner.__new__(r.Runner)
    runner.root, runner.models, runner.training = tmp_path, tmp_path / "models", tmp_path / "training"
    runner.owner, runner.owned = "test-online", []
    runner.command = lambda *args, **kwargs: "container-id"
    profile = tmp_path / "profiles/n1024-mini4"
    profile.mkdir(parents=True)
    native = runner.launch(profile, "mini", tp=4, length=1024, memory=1)
    assert "CUDA_VISIBLE_DEVICES=0,1,2,3" in native["command"]
    assert native["command"][native["command"].index("--max-model-len") + 1] == "1025"
    assert r.read(profile / "mini-engine.json")["kv_cache_memory_bytes"] == r.GIB
    mapper = runner.launch(profile, "mapper")
    assert "--gpus" not in mapper["command"] and "--device" in mapper["command"]
    assert "inkling.online.owner=test-online" in mapper["command"]
    assert "unsafe" not in json.dumps(mapper)
