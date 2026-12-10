"""CPU protocol gates; these do not claim actual GPU decode parity."""
import copy
from pathlib import Path

import pytest

from kvt_vllm.inkling_pilot import freeze_plan
from kvt_vllm.inkling_transfer import digest, save_rank
from scripts import inkling_official_receiver_queue as queue
from scripts.inkling_official_dispatch import LeaseUnavailable
from scripts.inkling_official_inventory import read, save, sha


def make_queue(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "code_pins", lambda: {"frozen.py": "abc"})
    receiver = tmp_path / "source"
    receiver.mkdir()
    info = {"identity": {"model_revision": "small-r", "world": 8}}
    save(receiver / "engine.json", info)
    recipe = {"base": "pinned-weight-sha"}
    recipe["recipe_digest"] = digest(recipe)
    jobs = []
    membership = {}
    for number in range(2):
        uid, artifact = f"q{number}", f"artifact{number}"
        ids = [number, 2, 3]
        item = dict(uid=uid, prefix_length=2, boundary={"input_ids": ids, "input_ids_sha256": digest(ids)},
                    generation={"max_tokens": 4, "seed": 42, "temperature": 0})
        plan = freeze_plan(dict(items=[item], quality={"config": {"arms": {"big": {"revision": "small-r"}}}}))
        mapping = dict(plan_sha256=plan["plan_sha256"], recipe=recipe,
                       items={uid: {"artifact": artifact, "translation": {"recipe_digest": recipe["recipe_digest"]}}})
        for rank in range(8):
            snapshot = dict(rank=rank, world=8, prefix_length=2, signature=["same-layout"])
            save_rank(receiver, artifact, snapshot, info["identity"], digest(ids[:2]))
        folder = tmp_path / str(number)
        save(folder / "plan.json", plan)
        save(folder / "mapping.json", mapping)
        jobs.append(dict(kind="generate", plan=str(folder / "plan.json"), plan_sha256=plan["plan_sha256"],
                         mapping=str(folder / "mapping.json"), mapping_sha256=sha(folder / "mapping.json"),
                         receiver=str(receiver), native_groups=[[uid]]))
        membership[uid] = dict(original_input_ids_sha256=digest(ids), generation=item["generation"],
                               historical_native_batch_uids=[uid])
    save(tmp_path / "engine.json", {"settings": "frozen"})
    save(tmp_path / "membership.json", membership)
    config = dict(purpose="development_gate", tp=8, batch_tokens=2048, quality_batch=1,
                  recipe_digest=recipe["recipe_digest"], revision="small-r", model="small",
                  max_model_len=7, target_cache_limit_gib=1, gpu_memory_utilization=.9,
                  engine_config=str(tmp_path / "engine.json"), gpu_lock=str(tmp_path / "gpu.lock"),
                  official_gpu_lease=str(tmp_path / "lease.json"), jobs=jobs)
    path = tmp_path / "config.json"
    save(path, config)
    return path, config


def test_stage_pins_recipe_input_groups_and_actual_rank_bytes(monkeypatch, tmp_path):
    path, config = make_queue(tmp_path, monkeypatch)
    out = tmp_path / "out"
    queue.stage(path, out)
    _, prepared = queue.validate(out)
    assert len(prepared["jobs"]) == 2
    assert (out / "small/artifact0.rank0.pt").samefile(tmp_path / "source/artifact0.rank0.pt")
    assert prepared["target_cache_bytes"] > 0
    mapping = read(Path(config["jobs"][0]["mapping"]))
    mapping["recipe"]["base"] = "another-checkpoint"
    with pytest.raises(ValueError, match="candidate recipe differs"):
        queue.check_recipe(mapping, config)
    mapping = read(Path(config["jobs"][0]["mapping"]))
    mapping["items"]["q0"]["translation"]["recipe_digest"] = "other"
    with pytest.raises(ValueError, match="target belongs"):
        queue.check_recipe(mapping, config)
    membership = read(tmp_path / "membership.json")
    membership["q0"]["historical_native_batch_uids"] = ["q0", "missing-peer"]
    with pytest.raises(ValueError, match="split, reordered or regrouped"):
        queue.check_groups(read(Path(config["jobs"][0]["plan"])), membership, 8)
    config["target_cache_limit_gib"] = 0
    save(path, config)
    with pytest.raises(ValueError, match="budget exceeded"):
        queue.stage(path, tmp_path / "too-large")
    config["target_cache_limit_gib"] = 1
    save(path, config)
    (tmp_path / "source/artifact0.rank0.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="truncated or digest mismatched"):
        queue.stage(path, tmp_path / "corrupt")


def test_official_staging_rejects_changed_budget_even_with_new_plan_hash(monkeypatch, tmp_path):
    path, config = make_queue(tmp_path, monkeypatch)
    config.update(purpose="official_evaluation", quality_batch=8, membership=str(tmp_path / "membership.json"),
                  membership_sha256=sha(tmp_path / "membership.json"))
    spec = config["jobs"][0]
    plan = read(Path(spec["plan"]))
    plan["items"][0]["generation"]["max_tokens"] = 3
    plan.pop("plan_sha256")
    plan = freeze_plan(plan)
    save(spec["plan"], plan)
    spec["plan_sha256"] = plan["plan_sha256"]
    mapping = read(spec["mapping"])
    mapping["plan_sha256"] = plan["plan_sha256"]
    save(spec["mapping"], mapping)
    spec["mapping_sha256"] = sha(Path(spec["mapping"]))
    save(path, config)
    with pytest.raises(ValueError, match="official input or answer budget changed"):
        queue.stage(path, tmp_path / "changed-budget")


def test_receiver_single_boot_resume_hash_and_lease_gates(monkeypatch, tmp_path):
    path, _ = make_queue(tmp_path, monkeypatch)
    out = tmp_path / "out"
    queue.stage(path, out)
    boot, runs = [], []
    engine = object()
    monkeypatch.setattr(queue.pilot, "open_engine", lambda *args: boot.append(args) or engine)
    with pytest.raises(LeaseUnavailable):
        queue.run(out)
    assert not boot
    monkeypatch.setattr(queue, "check_gpu_lease", lambda *args: {})

    def decode(args, **kwargs):
        assert kwargs["engine"] is engine
        assert kwargs["receiver_root"] == out / "small"
        runs.append(args.directory)
        save(args.directory / "responses/mapped/answer.json", {"status": "ok", "answer_ids": [1]})

    monkeypatch.setattr(queue.replay, "run", decode)
    queue.run(out)
    assert len(boot) == 1 and len(runs) == 2
    assert read(out / "receiver-complete.json")["n"] == 2
    queue.run(out)
    assert len(boot) == 1 and len(runs) == 2
    save(out / "jobs/001/responses/mapped/answer.json", {"status": "ok", "answer_ids": [2]})
    with pytest.raises(ValueError, match="completed answer changed"):
        queue.run(out)
    assert len(boot) == 1


def test_recipe_distinguishes_native_routing_policy():
    recipe = {"base": "same"}
    recipe["recipe_digest"] = digest(recipe)
    mapping = {"recipe": recipe, "items": {}}
    config = {"recipe_digest": recipe["recipe_digest"], "route_policy": {"format": "different"}}
    with pytest.raises(ValueError, match="recipe route policy differs"):
        queue.check_recipe(copy.deepcopy(mapping), config)
