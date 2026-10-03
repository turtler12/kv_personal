import copy
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "generalization_comparator_tested", HERE / "compare_generalization.py"
)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def examples():
    out = {candidate: [] for candidate in module.CANDIDATES}
    for bucket in module.BUCKETS:
        for index in range(32):
            for candidate in module.CANDIDATES:
                kl = {
                    "starting_checkpoint": 0.8,
                    "duration_endpoint": 0.6,
                    "coverage_endpoint": 0.4,
                }[candidate]
                arms = {"mapped_correct_source": {"kl": kl, "nll_delta": 0.3}}
                arms.update(
                    {
                        control: {"kl": 1.0, "nll_delta": 0.9}
                        for control in module.CONTROLS
                    }
                )
                out[candidate].append(
                    {
                        "case_id": f"{bucket}-{index}",
                        "bucket": bucket,
                        "arms": arms,
                        "parity": {"passed": True},
                    }
                )
    return out


def test_relative_improvement_does_not_certify_absolute_quality():
    result = module.summarize(examples())
    assert result["classification"] == "COVERAGE_GENERALIZATION_SUPPORTED"
    assert not result["quality_certified"] and not result["promotion_allowed"]
    assert not result["route_qualified"]
    assert (
        result["qualification_allowed"] is False and result["winner_selected"] is False
    )
    assert all(
        not row["absolute_endpoint_references"]["mean_kl_at_most_0_02"]
        for row in result["primary_coverage_vs_duration"]["buckets"].values()
    )


def test_one_failed_bucket_cannot_be_hidden_by_pooled_improvement():
    rows = examples()
    for row in rows["coverage_endpoint"][32:]:
        row["arms"]["mapped_correct_source"]["kl"] = 0.59
    result = module.summarize(rows)
    assert result["classification"] == "COVERAGE_GENERALIZATION_NOT_SUPPORTED"
    assert result["primary_coverage_vs_duration"]["buckets"][module.BUCKETS[0]][
        "all_gates_passed"
    ]
    assert not result["primary_coverage_vs_duration"]["buckets"][module.BUCKETS[1]][
        "gates"
    ]["mean_kl_gain"]


def test_harmful_nll_tradeoff_is_separate():
    rows = examples()
    for row in rows["coverage_endpoint"]:
        row["arms"]["mapped_correct_source"]["nll_delta"] = 0.36
    assert module.summarize(rows)["classification"] == "COVERAGE_HARMFUL_TRADEOFF"


def test_harmful_tradeoff_requires_kl_improvement_in_both_buckets():
    rows = examples()
    for row in rows["coverage_endpoint"][:32]:
        row["arms"]["mapped_correct_source"]["nll_delta"] = 0.36
    for row in rows["coverage_endpoint"][32:]:
        row["arms"]["mapped_correct_source"]["kl"] = 0.59
    result = module.summarize(rows)
    assert not result["primary_coverage_vs_duration"]["buckets"][module.BUCKETS[0]][
        "gates"
    ]["mean_nll_preservation"]
    assert not result["primary_coverage_vs_duration"]["buckets"][module.BUCKETS[1]][
        "gates"
    ]["mean_kl_gain"]
    assert result["classification"] == "COVERAGE_GENERALIZATION_NOT_SUPPORTED"


def test_controls_need_all_three_on_same_twenty_cases():
    rows = examples()
    for index, row in enumerate(rows["coverage_endpoint"]):
        control = module.CONTROLS[index % 3]
        row["arms"][control]["kl"] = 0.2
    result = module.summarize(rows)
    assert result["classification"] == "COVERAGE_GENERALIZATION_NOT_SUPPORTED"
    assert all(
        row["cases_beating_all_controls"] == 0
        for row in result["primary_coverage_vs_duration"]["buckets"].values()
    )


def test_native_parity_failure_remains_failed():
    rows = examples()
    rows["duration_endpoint"][0]["parity"]["passed"] = False
    result = module.summarize(rows)
    assert not result["primary_coverage_vs_duration"]["buckets"][module.BUCKETS[0]][
        "gates"
    ]["native_parity"]
    assert result["classification"] == "COVERAGE_GENERALIZATION_NOT_SUPPORTED"


def test_unpaired_order_and_nonfinite_rejected():
    rows = examples()
    rows["coverage_endpoint"].reverse()
    with pytest.raises(module.ComparisonError):
        module.summarize(rows)
    rows = examples()
    rows["coverage_endpoint"][0]["arms"]["mapped_correct_source"]["kl"] = float("nan")
    with pytest.raises(module.ComparisonError):
        module.summarize(rows)


def test_actual_built_protocol_roundtrip_and_objective_mutation(monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(HERE))
    sys.modules.pop("objective_switch", None)
    protocol_path = HERE / "protocol-gh200-v1.json"
    assert protocol_path.exists(), (
        "Build the prospective protocol before this integration check"
    )
    protocol = json.loads(protocol_path.read_text())
    payload = json.loads((HERE / "cases-v1.json").read_text())
    assert module._protocol(protocol, protocol_path, payload) is protocol
    changed = copy.deepcopy(protocol)
    changed["objectives"]["pure_kl"]["weight_sweep"] = True
    with pytest.raises(module.ComparisonError):
        module._protocol(changed, protocol_path, payload)


def test_training_comparator_reads_actual_producer_checkpoint(monkeypatch, tmp_path):
    """Run the real checkpoint writer, then read it through the training verifier."""
    import sys
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(HERE))
    spec = importlib.util.spec_from_file_location(
        "checkpoint_producer", HERE / "pilot_driver.py"
    )
    assert spec is not None and spec.loader is not None
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    monkeypatch.setitem(
        sys.modules, "resource_guard", SimpleNamespace(binding=module.binding)
    )
    protocol = json.loads((HERE / "protocol-gh200-v1.json").read_text())
    payload = json.loads((HERE / "cases-v1.json").read_text())
    old_captures = json.loads((HERE / "upload-v1/training-captures.json").read_text())
    new_captures = {
        c["id"]: {
            "file": {"path": "/fake/" + c["id"] + ".pt", "bytes": 1, "sha256": "0" * 64}
        }
        for c in payload["cases"]
        if c["id"] not in old_captures
    }
    captures = {**old_captures, **new_captures}
    (tmp_path / "source").mkdir()
    (tmp_path / "source/captures.json").write_text(json.dumps(new_captures))
    root = tmp_path / "recipient/training/pure_kl"
    root.mkdir(parents=True)
    adapter = SimpleNamespace(state_dict=lambda: {})
    torch = SimpleNamespace(
        save=lambda _state, stream: stream.write(b"fixture-checkpoint")
    )
    endpoint = driver.save_checkpoint(
        adapter, "pure_kl", protocol, root, {"provenance": {}}, torch, 8192
    )
    schedule = module._schedule(payload)

    def write(name, value):
        (root / name).write_text(json.dumps(value))

    write(
        "arm-reset.json",
        {
            "optimizer_fresh": True,
            "optimizer_state_resumed": False,
            "starting_checkpoint": protocol["starting_checkpoint"],
            "schedule_sha256": module.canonical(schedule),
        },
    )
    write("starting-checkpoint.json", protocol["starting_checkpoint"])
    write(
        "ARM-COMPLETE.json",
        {
            "updates": 8192,
            "inherited_updates": 2048,
            "lineage_total_updates": 10240,
            "checkpoint": endpoint,
            "optimizer_deallocated": True,
            **module.NON_QUALIFYING,
        },
    )
    write(
        "training-summary.json",
        {
            "updates": 8192,
            "continuation_epochs": 1,
            "cumulative_endpoint_step": 10240,
            "starting_cumulative_step": 2048,
            "unique_cases": 8192,
            "cases_per_epoch": 8192,
            **module.NON_QUALIFYING,
            "checkpoint": endpoint,
            **{
                key: 8192
                for key in (
                    "optimizer_updates",
                    "teacher_forward_calls",
                    "mapped_forward_calls",
                    "source_mappings",
                )
            },
        },
    )
    write("model-before.json", {"unchanged": True})
    write("model-after.json", {"unchanged": True})
    write(
        "cleanup.json", {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    )
    monkeypatch.setattr(
        module, "_manifest", lambda _path, label: {"manifest_sha256": label}
    )
    rows = [
        {
            **entry,
            "objective": protocol["objectives"]["pure_kl"],
            "optimizer_updates": 1,
            "source_frozen": True,
            "recipient_frozen": True,
            "source_file": captures[entry["case_id"]]["file"],
            "kl_native_to_mapped": 0.1,
            "loss": 0.1,
            "pre_clip_grad_norm": 1.0,
            **module.NON_QUALIFYING,
        }
        for entry in schedule
    ]
    (root / "updates.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    _, actual_endpoint = module._training(tmp_path, protocol, payload)
    assert actual_endpoint == endpoint
    arm_complete = json.loads((root / "ARM-COMPLETE.json").read_text())
    for key in ("inherited_updates", "lineage_total_updates"):
        write("ARM-COMPLETE.json", {**arm_complete, key: 8192})
        with pytest.raises(module.ComparisonError, match="training completion changed"):
            module._training(tmp_path, protocol, payload)
    write("ARM-COMPLETE.json", arm_complete)
    for name, label in [
        ("ARM-COMPLETE.json", "training completion"),
        ("training-summary.json", "training summary"),
    ]:
        valid = json.loads((root / name).read_text())
        for key in module.NON_QUALIFYING:
            write(name, {**valid, key: True})
            with pytest.raises(
                module.ComparisonError, match=label + " publication flags changed"
            ):
                module._training(tmp_path, protocol, payload)
        write(name, valid)
    assert not (root / "step-08192.json").exists()
    (root / "endpoint-08192.json").rename(root / "step-08192.json")
    with pytest.raises(module.ComparisonError, match="endpoint-08192.json"):
        module._training(tmp_path, protocol, payload)


@pytest.mark.parametrize(
    "key,value",
    [
        ("optimizer_updates", 1),
        ("optimizer_updates", False),
        ("optimizer_updates", None),
        ("promotion_allowed", True),
        ("promotion_allowed", None),
    ],
)
def test_evaluation_rejects_training_or_promotion_rows(
    monkeypatch, tmp_path, key, value
):
    ids = [f"case-{i}" for i in range(64)]
    rows = [
        {
            "case_id": item,
            "candidate": "starting_checkpoint",
            "checkpoint_sha256": "a" * 64,
            "optimizer_updates": 0,
            **module.NON_QUALIFYING,
        }
        for item in ids
    ]
    rows[7][key] = value
    monkeypatch.setattr(module, "_jsonl", lambda _path: rows)
    monkeypatch.setattr(module, "_load_validator", lambda: object())
    payload = {"validation_ids": ids, "wrong_source_evidence": []}
    with pytest.raises(
        module.ComparisonError,
        match="evaluation (lineage|row publication flags) changed",
    ):
        module._evaluation(
            tmp_path,
            {
                "starting_checkpoint": {"sha256": "a" * 64},
                "duration_checkpoint": {"sha256": "c" * 64},
            },
            payload,
            {},
            {"sha256": "b" * 64},
            {},
        )


def test_recipient_scope_and_published_flags_cannot_claim_qualification():
    assert module.NON_QUALIFYING == {
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "winner_selected": False,
        "promotion_allowed": False,
    }
    valid = {
        "updates_per_arm": 8192,
        "inherited_updates": 2048,
        "lineage_total_updates": 10240,
        "evaluation_rows": 192,
        "training_only": False,
        "generalization_only": True,
        **module.NON_QUALIFYING,
    }
    module._validate_recipient_scope(valid)
    for key, value in valid.items():
        changed = not value if isinstance(value, bool) else value + 1
        with pytest.raises(
            module.ComparisonError, match="recipient lineage or scientific scope"
        ):
            module._validate_recipient_scope({**valid, key: changed})


def test_secondary_improvement_cannot_substitute_for_primary():
    rows = examples()
    for row in rows["coverage_endpoint"]:
        row["arms"]["mapped_correct_source"]["kl"] = 0.55
    result = module.summarize(rows)
    assert result["classification"] == "COVERAGE_GENERALIZATION_NOT_SUPPORTED"
    assert (
        result["secondary_coverage_vs_start"]["classification"]
        == "COVERAGE_GENERALIZATION_SUPPORTED"
    )
    assert result["primary_and_secondary_combined"] is False


def test_start_parity_changes_secondary_not_primary_contrast():
    rows = examples()
    rows["starting_checkpoint"][0]["parity"]["passed"] = False
    result = module.summarize(rows)
    assert result["classification"] == "COVERAGE_GENERALIZATION_SUPPORTED"
    assert (
        result["secondary_coverage_vs_start"]["classification"]
        == "COVERAGE_GENERALIZATION_NOT_SUPPORTED"
    )


@pytest.mark.parametrize(
    "marker",
    [
        "FAILED.json",
        "recipient/stage-error.json",
        "source/stage-error.json",
        "failure-final-cleanup.json",
    ],
)
def test_every_runtime_failure_marker_rejects_comparison(tmp_path, marker):
    module._reject_failed_run(tmp_path)
    path = tmp_path / marker
    path.parent.mkdir(exist_ok=True)
    path.write_text("{}")
    with pytest.raises(module.ComparisonError, match="run absent or failed"):
        module._reject_failed_run(tmp_path)


def test_comparator_replays_actual_producer_storage_receipt(monkeypatch, tmp_path):
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location(
        "coverage_storage_producer", HERE / "pilot_driver.py"
    )
    assert spec and spec.loader
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    payload = json.loads((HERE / "cases-v1.json").read_text())
    protocol = {
        "source_capture_storage_budget": {
            "minimum_free_bytes": 1 << 40,
            "checkpoint_output_allowance_bytes": 4 << 30,
            "bytes_per_source_element": 4,
            "publication_overhead_per_capture_bytes": 2 << 20,
            "fixed_metadata_allowance_bytes": 64 << 20,
            "disk_reserve_bytes": 30 << 30,
        },
        "source_capture_timing_basis": {"descriptive_only": True},
    }
    cases = [c for c in payload["cases"] if c["id"] not in payload["capture_reuse_ids"]]
    monkeypatch.setattr(
        driver.shutil, "disk_usage", lambda _: SimpleNamespace(free=2 << 40)
    )
    receipt = driver.source_capture_admission(protocol, cases, tmp_path)
    target = tmp_path / "source-capture-admission.json"
    target.write_text(json.dumps(receipt))
    module._source_admission(tmp_path, protocol, payload)
    for key, value in [
        (
            "projected_source_capture_bytes",
            receipt["projected_source_capture_bytes"] // 2,
        ),
        ("observed_free_bytes", (1 << 40) - 1),
        ("admission_passed", False),
    ]:
        target.write_text(json.dumps({**receipt, key: value}))
        with pytest.raises(module.ComparisonError, match="source storage admission"):
            module._source_admission(tmp_path, protocol, payload)


def test_new_route_validator_accepts_actual_gh_duration_evidence():
    """Bind the inherited validator/control checks to real Qwen→Phi evidence."""
    prior = HERE.parent / "natural-pure-kl-duration-v1"
    run = prior / "retrieved-v1/gh200/run-v1"
    payload = json.loads((prior / "cases-v1.json").read_text())
    captures = {
        **json.loads((prior / "upload-v1/training-captures.json").read_text()),
        **json.loads((run / "source/captures.json").read_text()),
    }
    candidate = run / "recipient/evaluation/duration_endpoint"
    first = json.loads((candidate / "measurements.jsonl").read_text().splitlines()[0])
    case = next(c for c in payload["cases"] if c["id"] == first["case_id"])
    wrong = {row["case_id"]: row for row in payload["wrong_source_evidence"]}
    observed = module._parsed_row(
        module._load_validator(), first, case, captures, wrong
    )
    assert observed["case_id"] == case["id"]
    assert observed["parity"]["passed"] is True
    manifests = json.loads((candidate / "adapter-before.json").read_text())
    controls = module._control(candidate, manifests[0]["manifest_sha256"])
    assert controls["candidate_manifest_sha256"] == manifests[0]["manifest_sha256"]


@pytest.mark.parametrize("field", list(module.NON_QUALIFYING))
def test_evaluation_rejects_every_publication_flag(monkeypatch, tmp_path, field):
    ids = [f"case-{i}" for i in range(64)]
    valid = [
        {
            "case_id": item,
            "candidate": "starting_checkpoint",
            "checkpoint_sha256": "a" * 64,
            "optimizer_updates": 0,
            **module.NON_QUALIFYING,
        }
        for item in ids
    ]
    monkeypatch.setattr(module, "_load_validator", lambda: object())
    for bad in (True, None, "missing"):
        rows = copy.deepcopy(valid)
        if bad == "missing":
            rows[7].pop(field)
        else:
            rows[7][field] = bad
        monkeypatch.setattr(module, "_jsonl", lambda _path: rows)
        with pytest.raises(
            module.ComparisonError, match="evaluation row publication flags changed"
        ):
            module._evaluation(
                tmp_path,
                {
                    "starting_checkpoint": {"sha256": "a" * 64},
                    "duration_checkpoint": {"sha256": "c" * 64},
                },
                {"validation_ids": ids, "wrong_source_evidence": []},
                {},
                {"sha256": "b" * 64},
                {},
            )


def test_freeze_rejects_every_publication_flag():
    protocol = {
        "starting_checkpoint": {"sha256": "a" * 64},
        "duration_checkpoint": {"sha256": "b" * 64},
        "duration_adapter_manifest": {"sha256": "c" * 64},
    }
    endpoint = {"sha256": "d" * 64}
    checkpoints = {
        "starting_checkpoint": protocol["starting_checkpoint"],
        "duration_endpoint": protocol["duration_checkpoint"],
        "coverage_endpoint": endpoint,
    }
    valid = {
        "unix": 1.0,
        "starting_checkpoint": protocol["starting_checkpoint"],
        "duration_checkpoint": protocol["duration_checkpoint"],
        "endpoints": {"pure_kl": endpoint},
        "candidates": checkpoints,
        "duration_adapter_manifest": protocol["duration_adapter_manifest"],
        "dev_evaluation_observed": False,
        **module.NON_QUALIFYING,
    }
    module._validate_freeze(valid, protocol, checkpoints, endpoint)
    for field in module.NON_QUALIFYING:
        for bad in (True, None, "missing"):
            changed = dict(valid)
            if bad == "missing":
                changed.pop(field)
            else:
                changed[field] = bad
            with pytest.raises(
                module.ComparisonError,
                match="endpoint freeze publication flags changed",
            ):
                module._validate_freeze(changed, protocol, checkpoints, endpoint)


def test_actual_protocol_rejects_every_readiness_publication_flag(monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(HERE))
    sys.modules.pop("objective_switch", None)
    path = HERE / "protocol-gh200-v1.json"
    protocol = json.loads(path.read_text())
    payload = json.loads((HERE / "cases-v1.json").read_text())
    read_json = module._json
    valid = read_json(HERE / "upload-v1/plan-data-readiness-v1.json")
    for field in module.NON_QUALIFYING:
        for bad in (True, None, "missing"):
            changed = dict(valid)
            if bad == "missing":
                changed.pop(field)
            else:
                changed[field] = bad
            monkeypatch.setattr(
                module,
                "_json",
                lambda p: changed
                if p.name == "plan-data-readiness-v1.json"
                else read_json(p),
            )
            with pytest.raises(
                module.ComparisonError,
                match="plan/data readiness publication flags changed",
            ):
                module._protocol(protocol, path, payload)
