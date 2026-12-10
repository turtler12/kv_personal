"""CPU gates only; actual batched receiver parity is a separate GPU requirement."""

from pathlib import Path

import pytest
from test_compact_protocol import plans

from kvt_vllm.inkling_compact_protocol import policy
from kvt_vllm.inkling_transfer import digest, save_rank, verify_ranks
from scripts import inkling_official_compact_queue as queue
from scripts.inkling_official_dispatch import LeaseUnavailable
from scripts.inkling_official_inventory import read, save, sha


def staged_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "code_pins", lambda: {"pinned.py": "unchanged"})
    source, physical, mapping = plans(False, (500, 2000), False)
    model = {"small": "mini-r", "big": "small-r"}
    receiver = tmp_path / "receiver"
    receiver.mkdir()
    info = {"identity": {"model": "/models/Small", "model_revision": "small-r", "world": 8}}
    save(receiver / "engine.json", info)
    mapper_source = tmp_path / "mapper.py"
    mapper_source.write_text("# frozen mapper\n")
    mapper = dict(
        label="grid-native-control",
        train_weights_sha256=None,
        model_code_sha256=sha(mapper_source),
        reduced_positions=True,
        kept_per_block=8,
        block=64,
        selector=False,
        native_grid_fraction=0.125,
    )
    recipe = dict(mapper, plan_sha256=physical["plan_sha256"], original_plan_sha256=source["plan_sha256"])
    mapping["mapper_digest"] = digest(recipe)
    for job in physical["items"]:
        entry = mapping["items"][job["uid"]]
        entry["recipe"] = recipe
        entry["translation"].update(source_identity=info["identity"], target_identity=info["identity"])
        for rank in range(8):
            save_rank(
                receiver,
                entry["artifact"],
                dict(rank=rank, world=8, prefix_length=job["prefix_length"], signature=["geometry"]),
                info["identity"],
                digest(job["boundary"]["input_ids"][: job["prefix_length"]]),
            )
        entry["rank_receipts"] = verify_ranks(
            receiver,
            entry["artifact"],
            info["identity"],
            job["prefix_length"],
            digest(job["boundary"]["input_ids"][: job["prefix_length"]]),
            8,
        )
    for name, value in (("source", source), ("physical", physical), ("mapping", mapping), ("engine", {"frozen": True})):
        save(tmp_path / (name + ".json"), value)
    spec = dict(
        kind="generate",
        source_plan=str(tmp_path / "source.json"),
        plan=str(tmp_path / "physical.json"),
        mapping=str(tmp_path / "mapping.json"),
        receiver_geometry=str(receiver / "engine.json"),
        receiver=str(receiver),
        native_groups=[["q0", "q1"]],
    )
    for key in ("source_plan", "plan", "mapping", "receiver_geometry"):
        spec[key + "_sha256"] = sha(Path(spec[key]))
    config = dict(
        purpose="development_gate",
        tp=8,
        batch_tokens=2048,
        quality_batch=2,
        mapper_policy=mapper,
        route_policy=policy(),
        model_revisions=model,
        mapper_source=str(mapper_source),
        jobs=[spec],
        max_model_len=5000,
        target_cache_limit_gib=1,
        model="/models/Small",
        gpu_memory_utilization=0.9,
        engine_config=str(tmp_path / "engine.json"),
        gpu_lock=str(tmp_path / "gpu.lock"),
        official_gpu_lease=str(tmp_path / "lease.json"),
    )
    config["candidate_digest"] = digest({k: config[k] for k in ("mapper_policy", "route_policy", "model_revisions")})
    path = tmp_path / "config.json"
    save(path, config)
    return path, config


def test_stage_validates_actual_physical_targets_and_preserves_originals(tmp_path, monkeypatch):
    path, config = staged_inputs(tmp_path, monkeypatch)
    out = tmp_path / "out"
    queue.stage(path, out)
    _, prepared = queue.validate(out)
    assert prepared["jobs"][0]["n"] == 2
    assert (out / "small/compact-0.rank0.pt").samefile(tmp_path / "receiver/compact-0.rank0.pt")
    audit = read(out / "jobs/000/input-audit.json")
    assert audit["q0"]["route"] == "compact_native_control"
    assert audit["q0"]["receiver_input_ids_sha256"] != audit["q0"]["original_input_ids_sha256"]
    config["jobs"][0]["native_groups"] = [["q0"], ["q1"]]
    save(path, config)
    with pytest.raises(ValueError, match="reference groups"):
        queue.stage(path, tmp_path / "wrong-groups")
    config["jobs"][0]["native_groups"] = [["q0", "q1"]]
    save(path, config)
    (tmp_path / "receiver/compact-0.rank0.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest mismatched"):
        queue.stage(path, tmp_path / "bad-bytes")


def test_queue_lease_single_boot_resume_and_changed_answer_rejected(tmp_path, monkeypatch):
    path, _ = staged_inputs(tmp_path, monkeypatch)
    out = tmp_path / "out"
    queue.stage(path, out)
    boot = []
    engine = object()
    monkeypatch.setattr(queue.pilot, "open_engine", lambda *args: boot.append(args) or engine)
    with pytest.raises(LeaseUnavailable):
        queue.run(out)
    assert not boot
    monkeypatch.setattr(queue, "check_gpu_lease", lambda *args: {})

    def decode(args, **kwargs):
        assert kwargs["engine"] is engine
        assert kwargs["compact_source_plan"]["items"][0]["boundary"]["input_ids"] == list(range(515))
        for uid in ("q0", "q1"):
            save(args.directory / ("responses/mapped/" + uid + ".json"), dict(uid=uid, status="ok"))

    monkeypatch.setattr(queue.replay, "run", decode)
    queue.run(out)
    queue.run(out)
    assert len(boot) == 1
    save(out / "jobs/000/responses/mapped/q0.json", dict(uid="q0", status="ok", changed=True))
    with pytest.raises(ValueError, match="completed compact answer changed"):
        queue.run(out)


def test_learned_capture_requires_real_mini_depth_and_compressed_small_evidence():
    source, physical, mapping = plans(False, (500,), True)
    job = physical["items"][0]
    n, m = job["original_prefix_length"], job["prefix_length"]
    trans = mapping["items"]["q0"]["translation"]

    def refs(length, checksum):
        return [dict(rank=i, prefix_length=length, prefix_sha256=checksum) for i in range(8)]

    donor = dict(
        donor_step_trace=[[dict(tokens=n, visits=6)] for _ in range(8)],
        rank_receipts=refs(n, trans["original_prefix_sha256"]),
    )
    compact = dict(rank_receipts=refs(m, trans["compact_prefix_sha256"]))
    ranks = [dict(rank=i, sha256=str(i), file=f"rank{i}.pt") for i in range(8)]
    projected = dict(path="/capture/projected.pt", sha256="projected")
    trans.update(
        donor_capture_sha256=digest(donor),
        compact_small_capture_sha256=digest(compact),
        compact_small_rank_sha256=[r["sha256"] for r in ranks],
        projected_mini_ref=projected,
    )
    row = dict(
        uid="q0",
        input_ids_sha256=job["original_input_ids_sha256"],
        donor_capture=donor,
        periodic_auxiliary=dict(capture=compact, native_ranks=ranks),
        projected_mini=projected,
    )
    config = dict(
        purpose="official_evaluation",
        model_revisions={"small": "mini-r", "big": "small-r"},
        mapper_policy={"train_weights_sha256": "weights"},
    )
    manifest = dict(
        complete=True,
        plan_sha256=source["plan_sha256"],
        source_visit_limit=6,
        source_evaluation_only=True,
        small_full_original_prefill=False,
        checkpoint_index_sha256="weights",
        records=[row],
        mini={"identity": {"model_revision": "mini-r"}},
        small={"identity": {"model_revision": "small-r"}},
    )
    queue.check_capture_manifest(config, source, physical, mapping, manifest, verify_files=False)
    donor["donor_step_trace"][0][0]["visits"] = 48
    with pytest.raises(ValueError, match="actual Mini depth"):
        queue.check_capture_manifest(config, source, physical, mapping, manifest, verify_files=False)
    donor["donor_step_trace"][0][0]["visits"] = 6
    compact["rank_receipts"][0]["prefix_length"] = n
    with pytest.raises(ValueError, match="rank receipts differ"):
        queue.check_capture_manifest(config, source, physical, mapping, manifest, verify_files=False)


def test_genuine_capture_subset_must_preserve_source_items_and_parent():
    from kvt_vllm.inkling_pilot import freeze_plan

    source, physical, mapping = plans(True, (1073, 2000), True)
    capture = {k: v for k, v in source.items() if k != "plan_sha256"}
    capture.update(items=[source["items"][1]], parent_plan_sha256=source["plan_sha256"])
    capture = freeze_plan(capture)
    # The parent check happens before the deliberately absent capture metadata.
    bad = dict(capture, parent_plan_sha256="wrong")
    bad.pop("plan_sha256")
    bad = freeze_plan(bad)
    with pytest.raises(ValueError, match="subset parent differs"):
        queue.check_capture_manifest({}, source, physical, mapping, {}, verify_files=False, capture_plan=bad)
    import copy

    bad = copy.deepcopy(capture)
    bad["items"][0]["generation"]["max_tokens"] = 1
    bad.pop("plan_sha256")
    bad = freeze_plan(bad)
    with pytest.raises(ValueError, match="changed source prompts"):
        queue.check_capture_manifest({}, source, physical, mapping, {}, verify_files=False, capture_plan=bad)


def test_model_path_mismatch_is_rejected_before_any_gpu_boot(tmp_path, monkeypatch):
    path, config = staged_inputs(tmp_path, monkeypatch)
    config["model"] = "/host/downloads/Small"
    save(path, config)
    monkeypatch.setattr(queue.pilot, "open_engine", lambda *args: pytest.fail("CPU staging must not boot a model"))
    with pytest.raises(ValueError, match="model path differs"):
        queue.stage(path, tmp_path / "wrong-path")
