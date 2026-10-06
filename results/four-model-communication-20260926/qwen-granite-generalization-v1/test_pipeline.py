from __future__ import annotations
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


builder = load("qgg_builder_test", "build_bundle.py")
phase = load("qgg_phase_test", "eval_phase.py")
compare = load("qgg_compare_test", "compare_generalization.py")
collector = load("qgg_collector_test", "collect_evaluation.py")
operate = load("qgg_operate_test", "operate.py")
evaluator = load("qgg_evaluator_test", "evaluate_generalization.py")


def test_protocol_binds_frozen_science_and_empty_owner_baseline():
    c = builder.protocol()
    assert c["schema"] == "qwen-granite-generalization-config/v1"
    assert (
        c["plan"]["sha256"] == phase.PLAN_SHA256
        and c["data"]["sha256"] == phase.DATA_SHA256
    )
    assert (
        c["dimensions"] == phase.DIMENSIONS
        and c["cuda"]["external_owner_baseline"] == []
    )
    assert "protected_pid" not in c["cuda"]
    assert "training" not in c
    assert set(c["code"]) == {
        "driver",
        "launcher",
        "comparator",
        "postprocessor",
    }
    assert c["code"]["comparator"]["sha256"] == hashlib.sha256(
        (HERE / "compare_generalization.py").read_bytes()
    ).hexdigest()
    assert c["tensor_budget"] == {
        "source_prefix_tokens": 26322,
        "source_raw_bytes": 7762673664,
        "native_raw_bytes": 805421056,
        "raw_bytes": 8568094720,
        "serialized_bytes_maximum": 9693339648,
        "new_files": 128,
        "disk_reserve_bytes": 30 << 30,
    }
    assert (
        c["initialized_checkpoint"]["sha256"]
        == "9d089474108b65b3d9593fddded778d3fb3cfa6e4e9230be0959b1571a41605e"
    )
    assert (
        c["endpoint_checkpoint"]["sha256"]
        == "0a4ef148ca330a493d107d6e36d914a1f813b934e0a4fa459190b20ff3e3e620"
    )
    assert (
        c["seeded_checkpoint"]["sha256"]
        == "097cb1f6192fc6755de3f675b61df60aa356815f6bca258c513fe1c5c3a61cf3"
    )


def test_cpu_validation_checks_full_frozen_metadata_before_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    c = builder.protocol()
    p = tmp_path / "protocol.json"
    p.write_text(json.dumps(c, sort_keys=True))
    source = builder.sources()

    def local(value):
        name = Path(value["path"]).name
        if name == "protocol-gh200-v1.json":
            return p
        return source[name]

    monkeypatch.setattr(phase, "check", local)
    monkeypatch.setattr(
        phase, "stat_check", lambda value, accepted: Path(value["path"])
    )
    monkeypatch.setattr(
        phase, "sha256", lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    )
    result = phase.validate_only(p, hashlib.sha256(p.read_bytes()).hexdigest())
    assert result["cpu_validation_passed"] is True and result["gpu_started"] is False
    assert result["cases"] == 64 and result["mapping"] == list(phase.MAPPING)


def test_stat_anchor_requires_empty_owner_and_no_historical_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    c = builder.protocol()
    source = builder.sources()
    stats = json.loads(source["checkpoint-stat-identities-v1.json"].read_text())
    stats["gpu_owners"] = [{"pid": 25085}]
    bad = tmp_path / "checkpoint-stat-identities-v1.json"
    bad.write_text(json.dumps(stats))
    c["checkpoint_stat_identities"] = {
        "path": str(bad),
        "bytes": bad.stat().st_size,
        "sha256": hashlib.sha256(bad.read_bytes()).hexdigest(),
    }
    p = tmp_path / "protocol.json"
    p.write_text(json.dumps(c, sort_keys=True))

    def local(value):
        name = Path(value["path"]).name
        if name == "checkpoint-stat-identities-v1.json":
            return bad
        if name == "protocol-gh200-v1.json":
            return p
        return source[name]

    monkeypatch.setattr(phase, "check", local)
    monkeypatch.setattr(phase, "stat_check", lambda *_: Path("/tmp/x"))
    with pytest.raises(phase.EvaluationError, match="stat inventory"):
        phase.validate_config(c, p, hashlib.sha256(p.read_bytes()).hexdigest())


@pytest.mark.parametrize(
    ("source_name", "config_key", "mutation", "message"),
    [
        ("fit-acceptance-v1.json", "fit_acceptance", "flag", "flags changed"),
        ("fit-result.json", "fit_result", "flag", "flags changed"),
        (
            "fit-physical-closure-v1.json",
            "fit_physical_closure",
            "flag",
            "flags changed",
        ),
        ("fit-acceptance-v1.json", "fit_acceptance", "schema", "lineage changed"),
        ("fit-result.json", "fit_result", "schema", "lineage changed"),
        (
            "fit-physical-closure-v1.json",
            "fit_physical_closure",
            "schema",
            "lineage changed",
        ),
        (
            "fit-acceptance-v1.json",
            "fit_acceptance",
            "result_hash",
            "lineage changed",
        ),
    ],
)
def test_fit_evidence_must_crosslink_and_remain_unqualified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    , source_name: str, config_key: str, mutation: str, message: str
):
    c = builder.protocol()
    source = builder.sources()
    value = json.loads(source[source_name].read_text())
    if mutation == "flag":
        value["quality_certified"] = True
    elif mutation == "schema":
        value["schema"] = "wrong/v1"
    else:
        value["result"]["sha256"] = "0" * 64
    bad = tmp_path / source_name
    bad.write_text(json.dumps(value))
    c[config_key] = {
        "path": str(bad),
        "bytes": bad.stat().st_size,
        "sha256": hashlib.sha256(bad.read_bytes()).hexdigest(),
    }
    p = tmp_path / "protocol.json"
    p.write_text(json.dumps(c, sort_keys=True))

    def local(value):
        name = Path(value["path"]).name
        if name == source_name:
            return bad
        if name == "protocol-gh200-v1.json":
            return p
        return source[name]

    monkeypatch.setattr(phase, "check", local)
    monkeypatch.setattr(phase, "stat_check", lambda *_: Path("/tmp/x"))
    with pytest.raises(phase.EvaluationError, match=message):
        phase.validate_config(c, p, hashlib.sha256(p.read_bytes()).hexdigest())


def row(case: int, bucket: str, start: bool) -> dict:
    kl = 0.30 if start else 0.10
    arms = {
        name: {
            "kl": (kl if name == "mapped_correct_source" else 1.0),
            "nll_delta": (
                (0.1 if start else 0.0) if name == "mapped_correct_source" else 1.0
            ),
            "evidence": {},
        }
        for name in (
            "native_cached",
            "mapped_correct_source",
            "physical_source_zero",
            "within_bucket_wrong_source",
            "seeded_untrained",
        )
    }
    arms["native_cached"]["kl"] = 0.0
    arms["native_cached"]["nll_delta"] = 0.0
    return {
        "case_id": f"c{case}",
        "bucket": bucket,
        "parity": {"passed": True},
        "arms": arms,
    }


def test_comparator_uses_fit_endpoint_alias_and_frozen_truth_table():
    start = []
    end = []
    for i in range(64):
        bucket = "approximately-256" if i < 32 else "approximately-512"
        start.append(row(i, bucket, True))
        end.append(row(i, bucket, False))
    result = compare.summarize({"initialized_start": start, "fit_endpoint": end})
    assert result["classification"] == "QWEN_GRANITE_GENERALIZATION_SUPPORTED"
    assert (
        result["baseline"] == "initialized_start"
        and result["candidate"] == "fit_endpoint"
    )


def test_comparator_rejects_failed_parity():
    values = [
        row(i, "approximately-256" if i < 32 else "approximately-512", True)
        for i in range(64)
    ]
    endpoint = copy.deepcopy(values)
    endpoint[0]["parity"]["passed"] = False
    with pytest.raises(ValueError, match="parity"):
        compare.summarize({"initialized_start": values, "fit_endpoint": endpoint})


def test_collector_enumerates_exact_pt_set_before_first_hash():
    source = collector.REMOTE_CHECK
    enumerate_at = source.index("for path in parent.rglob('*.pt')")
    marker_at = source.index("'prehash-metadata-validated'")
    hash_at = source.index("for path,want in zip(expected")
    assert enumerate_at < marker_at < hash_at
    assert "if sorted(physical)!=sorted(expected)" in source
    assert "'new_tensor_files_rehashed':128" in source
    assert "'historical_checkpoint_files_rehashed':0" in source


def test_collector_replays_fresh_stats_and_control_invariance():
    source = collector.REMOTE_CHECK
    assert "current=stat(pathlib.Path(config[key]['path']))" in source
    assert "current!=accepted_by[config[key]['path']]" in source
    assert "process_rss_bytes" in source and ".get('rss_bytes'" not in source
    assert "source model changed" in source and "source cleanup changed" in source
    assert "seeded-untrained adapter changed" in source


def test_remote_resource_validator_rejects_missing_or_renamed_rss():
    tree = ast.parse(collector.REMOTE_CHECK)
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    namespace = {"math": __import__("math")}
    exec(
        compile(
            ast.Module(
                body=[functions["resource"], functions["admission"]], type_ignores=[]
            ),
            "<resource>",
            "exec",
        ),
        namespace,
    )
    c = builder.protocol()
    row = {
        "stage": "source-model-loaded",
        "gpu": {
            "uuid": c["cuda"]["gpu_uuid"],
            "free_bytes": 64 << 30,
            "total_bytes": 96 << 30,
        },
        "host_memory": {
            "available_bytes": 128 << 30,
            "process_rss_bytes": 1 << 30,
        },
        "processes": [{"pid": 123, "used_bytes": 1 << 30}],
        "own_bytes": 1 << 30,
        "free_disk_bytes": 64 << 30,
        "unix": 1.0,
        "allocated_bytes": 1,
        "reserved_bytes": 1,
        "peak_allocated_bytes": 1,
        "peak_reserved_bytes": 1,
    }
    namespace["resource"](row, c, 123)
    missing = copy.deepcopy(row)
    del missing["host_memory"]["process_rss_bytes"]
    with pytest.raises(RuntimeError, match="host shape"):
        namespace["resource"](missing, c, 123)
    renamed = copy.deepcopy(row)
    renamed["host_memory"]["rss_bytes"] = renamed["host_memory"].pop(
        "process_rss_bytes"
    )
    with pytest.raises(RuntimeError, match="host shape"):
        namespace["resource"](renamed, c, 123)
    no_owner = copy.deepcopy(row)
    no_owner["processes"] = []
    no_owner["own_bytes"] = 0
    with pytest.raises(RuntimeError, match="ownership evidence"):
        namespace["resource"](no_owner, c, 123)
    source_clean = copy.deepcopy(no_owner)
    source_clean.update(stage="source-clean", allocated_bytes=0, reserved_bytes=0)
    namespace["resource"](source_clean, c, 123)
    completed = copy.deepcopy(source_clean)
    completed["stage"] = "completed"
    namespace["resource"](completed, c, 123)
    retained_context = copy.deepcopy(row)
    retained_context.update(stage="source-clean", allocated_bytes=0, reserved_bytes=0)
    namespace["resource"](retained_context, c, 123)
    source_clean["allocated_bytes"] = 1
    with pytest.raises(RuntimeError, match="cleanup-stage ownership"):
        namespace["resource"](source_clean, c, 123)
    wrong_sum = copy.deepcopy(row)
    wrong_sum["own_bytes"] = 0
    with pytest.raises(RuntimeError, match="ownership evidence"):
        namespace["resource"](wrong_sum, c, 123)
    low_host = copy.deepcopy(row)
    low_host["host_memory"]["available_bytes"] = (
        c["cuda"]["minimum_host_available_bytes"] - 1
    )
    with pytest.raises(RuntimeError, match="ceiling"):
        namespace["resource"](low_host, c, 123)
    admission = {
        key: copy.deepcopy(value)
        for key, value in row.items()
        if key
        in {"gpu", "host_memory", "processes", "own_bytes", "free_disk_bytes", "unix"}
    }
    admission.update(
        schema="qwen-granite-generalization-admission/v1",
        processes=[],
        own_bytes=0,
        free_disk_bytes=(
            c["cuda"]["disk_reserve_bytes"]
            + c["tensor_budget"]["serialized_bytes_maximum"]
        ),
    )
    namespace["admission"](admission, c)
    admission["free_disk_bytes"] -= 1
    with pytest.raises(RuntimeError, match="capacity"):
        namespace["admission"](admission, c)
    assert "runtime controls changed" in collector.REMOTE_CHECK


def test_full_tensor_budget_is_reserved_at_admission():
    c = builder.protocol()
    assert phase.required_disk_bytes(c, admission=True) == (
        c["cuda"]["disk_reserve_bytes"]
        + c["tensor_budget"]["serialized_bytes_maximum"]
    )
    assert phase.required_disk_bytes(c, admission=False) == c["cuda"][
        "disk_reserve_bytes"
    ]


def test_postprocessor_rejects_symlink_binding(tmp_path: Path):
    target = tmp_path / "target.json"
    target.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="regular file"):
        evaluator.bind(link)


def test_operator_review_contract_requires_exact_payload_hashes():
    files = {
        "eval_phase.py": {"sha256": "d"},
        "launch_evaluation.py": {"sha256": "l"},
        "compare_generalization.py": {"sha256": "c2"},
        "evaluate_generalization.py": {"sha256": "p"},
    }
    review = {
        "schema": "qwen-granite-generalization-independent-readiness/v1",
        "verdict": "APPROVE_FIXED_GENERALIZATION_RUN",
        "approved": True,
        "config_sha256": "c",
        "manifest_sha256": "m",
        "archive_sha256": "a",
        "driver_sha256": "d",
        "launcher_sha256": "l",
        "comparator_sha256": "c2",
        "postprocessor_sha256": "p",
        **phase.FLAGS,
    }
    operate.validate_review(review, "c", "m", "a", files)
    review["archive_sha256"] = "bad"
    with pytest.raises(ValueError):
        operate.validate_review(review, "c", "m", "a", files)
