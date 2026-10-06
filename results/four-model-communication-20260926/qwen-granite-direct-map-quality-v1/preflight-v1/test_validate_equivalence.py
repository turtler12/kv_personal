"""Tampering tests on accepted metadata, with no tensor access or GPU imports."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "direct_equivalence", HERE / "validate_equivalence.py"
)
assert SPEC is not None and SPEC.loader is not None
V = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(V)
INPUTS = HERE.parent / "prospective-inputs-v1.json"
ROOT = HERE.parent.parent


@pytest.fixture(scope="module")
def accepted():
    p = json.loads(V.read_metadata(INPUTS, ROOT))
    docs = {
        name: json.loads(V.read_metadata(Path(binding["path"]), ROOT))
        for name, binding in p["artifacts"].items()
        if Path(binding["path"]).suffix == ".json"
    }
    return p, docs


def test_actual_frozen_chain_passes():
    r = V.validate(INPUTS, ROOT)
    assert r["verdict"] == "PASS_METADATA_CODE_EQUIVALENCE"
    assert r["current_remote_stat_verification_pending"] is True
    assert r["historical_tensor_files_opened"] == 0
    assert r["route_qualified"] is False


@pytest.mark.parametrize(
    "scope,path,value",
    [
        ("p", ("common_start", "sha256"), "0" * 64),
        ("p", ("historical_control", "sha256"), "0" * 64),
        ("p", ("maps", "source_layer_zero_anchor"), 1),
        ("p", ("maps", "direct_primary_monotone"), list(range(40))),
        ("p", ("new_training_arms",), ["normalized_depth", "direct_primary_monotone"]),
        ("p", ("fixed_training", "runtime_seed"), 2026100223),
        ("p", ("fixed_training", "objective"), "kl_cache_0p02_treatment"),
        ("p", ("fixed_training", "optimizer", "lr"), 0.001),
        ("p", ("models", "target", "load_dtype"), "float16"),
        ("p", ("historical_helpers", "mesh_adapter", "sha256"), "0" * 64),
        ("p", ("historical_control_stat", "inode"), 1),
        ("p", ("qualification_allowed",), True),
        ("d", ("control_summary", "schedule_sha256"), "0" * 64),
        ("d", ("endpoint_metadata", "optimizer_state_resumed"), True),
        ("d", ("runtime_controls", "matmul_allow_tf32"), True),
        ("d", ("accepted_training", "child_reaped"), False),
        ("d", ("accepted_config", "training", "scored_tokens"), 63),
        ("d", ("optimizer_final", "expected_step"), 959),
    ],
)
def test_contract_tampering_stops(accepted, scope, path, value):
    p, docs = copy.deepcopy(accepted)
    target = p if scope == "p" else docs
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(V.EquivalenceError):
        V.validate_contract(p, docs)


def test_schedule_reordering_stops(accepted):
    p, docs = copy.deepcopy(accepted)
    order = docs["training_data"]["training_order"]
    order[0], order[1] = order[1], order[0]
    with pytest.raises(V.EquivalenceError, match="order changed"):
        V.validate_contract(p, docs)


def test_modified_metadata_bytes_stops_before_parsing(tmp_path, accepted, monkeypatch):
    p = copy.deepcopy(accepted[0])
    bad = tmp_path / "bad.json"
    bad.write_text("not json")
    p["artifacts"] = {
        "accepted_config": dict(p["artifacts"]["accepted_config"], path=str(bad))
    }
    monkeypatch.setattr(V, "ARTIFACT_NAMES", {"accepted_config"})
    inp = tmp_path / "inputs.json"
    inp.write_text(json.dumps(p))
    with pytest.raises(V.EquivalenceError, match="content binding changed"):
        V.validate(inp, tmp_path)


def test_tensor_path_rejected_before_open(tmp_path, monkeypatch):
    def no_open(*args, **kwargs):
        pytest.fail("tensor path was opened")

    monkeypatch.setattr(V.os, "open", no_open)
    with pytest.raises(V.EquivalenceError, match="metadata/code paths"):
        V.read_metadata(tmp_path / "checkpoint.pt", tmp_path)


def test_symlink_rejected(tmp_path):
    target = tmp_path / "metadata.json"
    target.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(V.EquivalenceError, match="symlink"):
        V.read_metadata(link, tmp_path)


def test_extra_artifact_rejected(accepted):
    p, docs = copy.deepcopy(accepted)
    p["artifacts"]["extra"] = p["artifacts"]["training_data"]
    with pytest.raises(V.EquivalenceError, match="inventory changed"):
        V.validate_contract(p, docs)


def publication_fixture(tmp_path, monkeypatch):
    files = {
        name: tmp_path / filename
        for name, filename in (
            ("validator", "validator.py"),
            ("test", "test_validator.py"),
            ("review", "review.json"),
            ("input", "inputs.json"),
            ("early", "metadata.json"),
        )
    }
    for path in files.values():
        path.write_text("{}")
    review = dict(
        schema=V.REVIEW_SCHEMA,
        approved=True,
        verdict="APPROVE_METADATA_CODE_EQUIVALENCE_PREFLIGHT",
        files={
            name: V.metadata_binding(files[name], b"{}")
            for name in ("validator", "test")
        },
        **dict.fromkeys(V.FLAGS, False),
    )
    files["review"].write_text(json.dumps(review))
    monkeypatch.setattr(V, "HERE", tmp_path)
    monkeypatch.setattr(V, "SELF", files["validator"])
    monkeypatch.setattr(V, "TEST", files["test"])
    return files


@pytest.mark.parametrize("changed", ["validator", "test", "review", "input", "early"])
def test_same_size_replacement_cannot_publish(tmp_path, monkeypatch, changed):
    files = publication_fixture(tmp_path, monkeypatch)

    def replace_after_snapshot(inputs, root, snapshots):
        for name in ("input", "early"):
            V.read_metadata(files[name], root, snapshots)
        replacement = tmp_path / "replacement.json"
        replacement.write_bytes(files[changed].read_bytes())
        replacement.replace(files[changed])
        return dict(
            verdict="PASS_METADATA_CODE_EQUIVALENCE", **dict.fromkeys(V.FLAGS, False)
        )

    monkeypatch.setattr(V, "validate", replace_after_snapshot)
    output = tmp_path / "pass.json"
    with pytest.raises(
        V.EquivalenceError, match="snapshot changed|changed after snapshot"
    ):
        V.publish(files["input"], tmp_path, files["review"], output)
    assert not output.exists()


def test_exclusive_publication_and_late_replacement(tmp_path, monkeypatch):
    files = publication_fixture(tmp_path, monkeypatch)

    def rehearsal(inputs, root, snapshots):
        V.read_metadata(inputs, root, snapshots)
        return dict(
            verdict="PASS_METADATA_CODE_EQUIVALENCE", **dict.fromkeys(V.FLAGS, False)
        )

    monkeypatch.setattr(V, "validate", rehearsal)
    output = tmp_path / "pass.json"
    result = V.publish(files["input"], tmp_path, files["review"], output)
    assert result["code_lineage"]["review"]["path"] == str(files["review"])
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        V.publish(files["input"], tmp_path, files["review"], output)
    assert output.read_bytes() == original
    output.unlink()
    real_link = V.os.link

    def late_change(src, dst):
        real_link(src, dst)
        replacement = tmp_path / "replacement.py"
        replacement.write_bytes(files["validator"].read_bytes())
        replacement.replace(files["validator"])

    monkeypatch.setattr(V.os, "link", late_change)
    with pytest.raises(V.EquivalenceError, match="changed after snapshot"):
        V.publish(files["input"], tmp_path, files["review"], output)
    assert not output.exists()


def test_extra_review_authority_rejected(tmp_path, monkeypatch):
    files = publication_fixture(tmp_path, monkeypatch)
    review = json.loads(files["review"].read_text())
    review["gpu_authorized"] = True
    files["review"].write_text(json.dumps(review))
    output = tmp_path / "pass.json"
    with pytest.raises(V.EquivalenceError, match="independent code review changed"):
        V.publish(files["input"], tmp_path, files["review"], output)
    assert not output.exists()
