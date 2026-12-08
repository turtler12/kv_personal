import json
from types import SimpleNamespace

import pytest
from test_selective_donor import Tokenizer, original

from kvt_vllm import inkling_logit_distillation as d
from kvt_vllm import inkling_selective_donor as s
from kvt_vllm.inkling_transfer import digest


def fixtures(tmp_path, monkeypatch):
    for name in ("mini", "small", "checkpoint"):
        (tmp_path / name).mkdir()
    j = s.selective_job(original(), Tokenizer())
    plan = dict(plan_sha256="frozen", items=[j])
    (tmp_path / "mini/capture.json").write_text(json.dumps(dict(complete=True, plan_sha256="frozen", records={})))
    (tmp_path / "mini/engine.json").write_text(json.dumps(dict(identity={})))
    identity = dict(world=8)
    (tmp_path / "small/engine.json").write_text(json.dumps(dict(identity=identity, signature=[])))
    (tmp_path / "checkpoint/index.json").write_text(json.dumps(dict(run=dict(provenance={}))))
    monkeypatch.setattr(s, "file_digest", lambda _: "checkpoint")
    monkeypatch.setattr(s, "_check_index", lambda *a: dict(maps={}))
    adapter = digest([s.POLICY, "checkpoint"])
    artifact = "mapped-" + digest([adapter, j["memory"], identity])
    report = dict(plan_sha256="frozen", mapper_digest=adapter, items={})
    return j, plan, adapter, artifact, report


def test_completed_maps_are_verified_and_not_recomputed(tmp_path, monkeypatch):
    j, plan, adapter, artifact, report = fixtures(tmp_path, monkeypatch)
    ranks = [dict(rank=i) for i in range(8)]
    report["items"][j["uid"]] = dict(
        artifact=artifact,
        rank_receipts=ranks,
        translation=dict(
            mapper_sha256=adapter, memory=j["memory"], source_input_ids_sha256=digest(j["selective"]["donor_input_ids"])
        ),
    )
    (tmp_path / "mapping.json").write_text(json.dumps(report))
    monkeypatch.setattr(s, "verify_ranks", lambda *a: ranks)
    monkeypatch.setattr(s.mapping, "read_envelopes", lambda *a: pytest.fail("completed mapping was recomputed"))
    s.map_memory(SimpleNamespace(checkpoint=tmp_path / "checkpoint"), plan, tmp_path, reuse_completed=True)
    report["items"][j["uid"]]["translation"]["source_input_ids_sha256"] = "changed"
    (tmp_path / "mapping.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="frozen source"):
        s.map_memory(SimpleNamespace(checkpoint=tmp_path / "checkpoint"), plan, tmp_path, reuse_completed=True)


def test_partial_rank_files_preserved_before_cpu_recompute(tmp_path, monkeypatch):
    _, plan, _, artifact, report = fixtures(tmp_path, monkeypatch)
    (tmp_path / "mapping.json").write_text(json.dumps(report))
    partial = tmp_path / "small" / (artifact + ".rank0.pt.uuid.tmp")
    partial.write_bytes(b"partial evidence")

    def stop(*args):
        raise RuntimeError("stop before numerical work")

    monkeypatch.setattr(s.mapping, "read_envelopes", stop)
    with pytest.raises(RuntimeError, match="numerical"):
        s.map_memory(SimpleNamespace(checkpoint=tmp_path / "checkpoint"), plan, tmp_path, reuse_completed=True)
    assert not partial.exists()
    assert (tmp_path / "incomplete-map-recovery" / artifact / partial.name).read_bytes() == b"partial evidence"


def test_scoped_recovery_refuses_any_previously_attempted_logit(tmp_path):
    (tmp_path / "logits/teacher").mkdir(parents=True)
    (tmp_path / "logits/teacher/attempt.json").write_text('{"status":"attempting"}')
    with pytest.raises(ValueError, match="already attempted"):
        d.verify_captured_heads({}, tmp_path)
