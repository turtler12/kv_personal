import copy
import hashlib
import json
from contextlib import contextmanager

import pytest
from test_selective_donor import Tokenizer, original

from kvt_vllm import inkling_linked_development as d
from kvt_vllm.inkling_transfer import atomic_write, digest
from scripts import inkling_linked_dev32_run as host


class LinkedTokenizer(Tokenizer):
    def decode_batch(self, rows, **kwargs):
        return [self.decode(row, **kwargs) for row in rows]


@pytest.fixture
def frozen(monkeypatch):
    tasks = ["locomo@off", "longbench2_chat@off", "quality_chat@off", "ruler@off"]
    items = []
    for i in range(64):
        job = original(2000 if i < 32 else 120, uid=str(i))
        job["boundary"]["eval_id"] = tasks[i // 8] if i < 32 else "short"
        items.append(job)
    native = d.pilot.freeze_plan(dict(kind="quality", quality={}, items=items))
    router = dict(
        original_plan_sha256=native["plan_sha256"],
        routes={
            j["uid"]: dict(route="transfer" if i < 22 else "native", original_sha256=j["boundary"]["input_ids_sha256"])
            for i, j in enumerate(items)
        },
    )
    raw = json.dumps(router).encode()
    monkeypatch.setattr(d, "ORIGINAL", native["plan_sha256"])
    monkeypatch.setattr(d, "ROUTER", hashlib.sha256(raw).hexdigest())
    return native, raw


def test_exact32_and_unchanged22_42_policy(frozen):
    native, raw = frozen
    plan, decl = d.freeze(native, LinkedTokenizer(), raw)
    assert len(plan["items"]) == 32
    assert decl["service"]["linked_transfer_uids"] == [str(i) for i in range(22)]
    assert len(decl["service"]["native_fallback_uids"]) == 42
    assert plan["batch_schedule"] == [8] * 4
    assert decl["mapper_sha256"] == digest([d.linked.POLICY, d.CHECKPOINT])
    assert not decl["confirmation_release_authority"]
    assert all(len(j["selective"]["donor_input_ids"]) <= 1024 for j in plan["items"])
    assert all(j["generation"]["max_tokens"] == 2048 for j in plan["items"])
    for j in plan["items"]:
        d.donor.validate_job(j)


@pytest.mark.parametrize("change", ["router", "source", "generation", "selector"])
def test_freeze_rejects_pin_and_generation_changes(frozen, monkeypatch, change):
    native, raw = frozen
    if change == "router":
        raw += b" "
    elif change in ("source", "generation"):
        native = copy.deepcopy(native)
        native["items"][0]["generation"]["max_tokens"] = 1024
        native = d.pilot.freeze_plan({k: v for k, v in native.items() if k not in ("format", "plan_sha256")})
        if change == "generation":
            old = json.loads(raw)
            old["original_plan_sha256"] = native["plan_sha256"]
            raw = json.dumps(old).encode()
            monkeypatch.setattr(d, "ORIGINAL", native["plan_sha256"])
            monkeypatch.setattr(d, "ROUTER", hashlib.sha256(raw).hexdigest())
    else:
        monkeypatch.setattr(d, "SELECTOR", "wrong")
    with pytest.raises(ValueError):
        d.freeze(native, LinkedTokenizer(), raw)


def completion_fixture(root, monkeypatch):
    for folder in ("mini", "replay-responses/mapped_replay", "replay-responses/evidence_only"):
        (root / folder).mkdir(parents=True)
    plan = dict(plan_sha256="plan", items=[])
    mapped = dict(plan_sha256="plan", mapper_digest="mapper", items={})
    capture = dict(plan_sha256="plan", complete=True, records={})
    ranksets = {}
    for i in range(32):
        uid = str(i)
        source_ids = [i + 100]
        prefix = [1, 2]
        job = dict(
            uid=uid,
            selective=dict(donor_input_ids=source_ids),
            boundary=dict(input_ids=prefix + [3]),
            prefix_length=2,
            replay=dict(compressed_input_ids=[1, 3]),
            generation=dict(max_tokens=2048),
        )
        plan["items"].append(job)
        source_ranks = [dict(rank=0, sha256="source")]
        target_ranks = [dict(rank=r, sha256=str(r)) for r in range(8)]
        source = dict(artifact="source" + uid, input_ids=source_ids, rank_receipts=source_ranks)
        entry = dict(
            artifact="target" + uid,
            donor_capture=source,
            rank_receipts=target_ranks,
            translation=dict(source_identity={}, target_identity={}),
        )
        ranksets[source["artifact"]] = source_ranks
        ranksets[entry["artifact"]] = target_ranks
        capture["records"][uid] = source
        mapped["items"][uid] = entry
        for arm in ("mapped_replay", "evidence_only"):
            ids = job["boundary"]["input_ids"] if arm == "mapped_replay" else job["replay"]["compressed_input_ids"]
            row = dict(
                status="ok",
                plan_sha256="plan",
                generation=job["generation"],
                actual_input_ids=ids,
                actual_input_ids_sha256=digest(ids),
                batch_size=8,
                identity={"world": 8},
            )
            if arm == "mapped_replay":
                row.update(
                    mapping_receipt=entry,
                    load_receipts=[
                        dict(
                            rank=r,
                            rank_sha256=str(r),
                            prefix_length=2,
                            prefix_sha256=digest(prefix),
                            prefill_complete=True,
                        )
                        for r in range(8)
                    ],
                )
            atomic_write(root / "replay-responses" / arm / (digest(uid) + ".json"), row)
    atomic_write(root / "predeclared-policies.json", dict(mapper_sha256="mapper", freeze_sha256="freeze"))
    atomic_write(root / "mapping.json", mapped)
    atomic_write(root / "mini/capture.json", capture)
    monkeypatch.setattr(d, "verify_ranks", lambda root, artifact, *args: ranksets[artifact])
    return plan


@pytest.mark.parametrize("fault", [None, "source", "batch", "load", "ids", "control_injection", "identity"])
def test_completion_all32_receipts(tmp_path, monkeypatch, fault):
    plan = completion_fixture(tmp_path, monkeypatch)
    if fault == "source":
        path = tmp_path / "mini/capture.json"
        row = json.loads(path.read_text())
        row["records"]["0"]["input_ids"] = [999]
        atomic_write(path, row)
    elif fault:
        arm = "evidence_only" if fault in ("control_injection", "identity") else "mapped_replay"
        path = tmp_path / "replay-responses" / arm / (digest("0") + ".json")
        row = json.loads(path.read_text())
        if fault == "batch":
            row["batch_size"] = 1
        if fault == "load":
            row["load_receipts"][7]["rank_sha256"] = "wrong"
        if fault == "ids":
            row["actual_input_ids"] = [4]
        if fault == "identity":
            row["identity"] = {"world": 1}
        if fault == "control_injection":
            row["load_receipts"] = [{}]
        atomic_write(path, row)
    if fault:
        with pytest.raises(ValueError):
            d.completion(tmp_path, plan)
        assert not (tmp_path / "completion.json").exists()
    else:
        d.completion(tmp_path, plan)
        assert json.loads((tmp_path / "completion.json").read_text())["answers"] == 64


def test_host_preflight_before_gpu_and_paired_batch8(tmp_path, monkeypatch):
    (tmp_path / "results").mkdir()
    atomic_write(tmp_path / "results/plan.json", dict(plan_sha256=host.PLAN))
    atomic_write(tmp_path / "results/predeclared-policies.json", dict(freeze_sha256=host.FREEZE))
    events = []

    @contextmanager
    def acquire(*args):
        events.append("lease")
        yield
        events.append("release")

    monkeypatch.setattr(host, "acquire", acquire)
    monkeypatch.setattr(host, "mirror", lambda *args: None)
    monkeypatch.setattr(host, "phase", lambda config, name, args, gpu=False: events.append(name))
    config = dict(
        root=str(tmp_path),
        frozen_file_sha256={},
        mini_revision="mini",
        small_revision="small",
        mirror="mirror",
        source_revision="revision",
    )
    host.run(config)
    assert events == ["verify", "lease", "donor", "release", "map", "lease", "receiver", "release", "completion"]
    assert json.loads((tmp_path / "round.json").read_text())[0]["mapped_batch"] == 8
    events.clear()

    def fail(*args):
        raise ValueError("preflight")

    monkeypatch.setattr(host, "phase", fail)
    with pytest.raises(ValueError):
        host.run(config)
    assert events == []
