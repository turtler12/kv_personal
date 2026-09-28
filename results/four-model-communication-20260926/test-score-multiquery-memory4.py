import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).with_name("score-multiquery-memory4-run.py")
SPEC = importlib.util.spec_from_file_location("score_multiquery_run", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
SCORER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCORER)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trace():
    return [{
        "model_id": "phi3", "model_artifacts_sha256": "target-artifacts",
        "cache_present": True, "cache_seq_length": 20, "prefix_tokens_forwarded": 0,
        "used_native_prefix": False, "generated_native_prefix": False,
        "input_tokens": 3,
    }]


def rows(improved):
    result = []
    for category in ("lookup", "prose", "relation", "comparison"):
        for index in range(32):
            result.append({
                "case_id": f"{category}-{index}", "category": category, "gold": "gold",
                "mapped": {"response": "gold" if improved else "wrong", "forward_trace": trace()},
                "native": {"response": "gold"},
                "mapped_correct": bool(improved), "native_correct": True,
            })
    for index in range(256):
        delta = 0.5 if improved else 1.0
        result.append({
            "case_id": f"natural-{index}", "category": "natural",
            "mapped": {"nll": 2.0 + delta, "scored_tokens": 64, "forward_trace": trace()},
            "native": {"nll": 2.0, "scored_tokens": 64}, "nll_delta": delta,
        })
    return result


def write_evaluation(run, step, improved):
    evidence = rows(improved)
    path = run / f"dev-step-{step:05d}.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in evidence))
    write_json(run / f"dev-step-{step:05d}-summary.json", {
        "native_regressions": 0 if improved else 128,
        "mapped_correct": 128 if improved else 0,
        "native_correct": 128,
        "mean_nll_delta": 0.5 if improved else 1.0,
    })


def make_fixture(tmp_path, *, steps=(0, 2), complete=False):
    root = tmp_path / "results"
    run = root / "mps-qwen-phi-train-multiquery-v1-memory4"
    run.mkdir(parents=True)
    train_cases = [{"id": "train"}]
    dev_cases = [{"id": "dev"}]
    train_path = root / "data-scale-v1/train.json"
    dev_path = root / "data-scale-v1/dev.json"
    write_json(train_path, train_cases)
    write_json(dev_path, dev_cases)
    models = {
        "qwen3": {"identity": "qwen@rev", "artifact_manifest": {"manifest_sha256": "source-artifacts"}},
        "phi3": {"identity": "phi@rev", "artifact_manifest": {"manifest_sha256": "target-artifacts"}},
    }
    manifest_path = root / "candidate-v3-frozen-local.json"
    write_json(manifest_path, {"models": models})
    hypothesis = {
        "source": "qwen3", "target": "phi3", "adapter_kind": "position",
        "warmstart_sha256": "parent-checkpoint", "target_supervision": "online",
        "schedule": {"steps": 4, "evaluate_every": 2, "learning_rate": 3e-5,
                     "kl_weight": 1.0, "mse_weight": 0.02, "rank": 256,
                     "residual_rank": 64, "seed": 20260926, "queries_per_prefix": 8},
        "development_promotion_screen": {
            "native_regressions_maximum_fraction_of_reference": 0.5,
            "mean_nll_delta_maximum_fraction_of_reference": 0.7,
            "natural_documents_improved_minimum": 192,
        },
        "freeze_files": {
            "data-scale-v1/train.json": file_sha(train_path),
            "data-scale-v1/dev.json": file_sha(dev_path),
            "candidate-v3-frozen-local.json": file_sha(manifest_path),
        },
    }
    hypothesis_path = root / "iteration-multiquery-v1-hypothesis.json"
    write_json(hypothesis_path, hypothesis)
    amendment_path = root / "multiquery-memory4-amendment.json"
    write_json(amendment_path, {
        "schema": "mesh-multiquery-memory-amendment/v4", "quality_certified": False,
        "checkpoint_promotion_allowed": False, "readiness_passed": False,
        "scientific_hypothesis": "iteration-multiquery-v1-hypothesis.json",
        "scientific_hypothesis_sha256": file_sha(hypothesis_path),
        "frozen_adapter_sha256": "a" * 64,
    })
    source_capture = root / "mps-capture-qwen3-train-scale-v1"
    dev_capture = root / "mps-capture-qwen3-dev-scale-v1"
    write_json(source_capture / "cases.json", train_cases)
    write_json(dev_capture / "cases.json", dev_cases)
    write_json(run / "cases.json", train_cases)
    execution = run / "execution-mesh_campaign.py"
    execution.write_text("# frozen source\n")
    adapter_execution = run / "execution-mesh_adapter.py"
    adapter_execution.write_text("# reviewed memory adapter\n")
    architectures_execution = run / "execution-mesh_architectures.py"
    architectures_execution.write_text("# reviewed memory architectures\n")
    arguments = {
        "mode": "train", "source": "qwen3", "target": "phi3", "device": "mps",
        "dtype": "float16", "attention": "eager", "target_supervision": "online",
        "switch_target_supervision": True, "adapter_kind": "position", "rank": 256,
        "residual_rank": 64, "queries_per_prefix": 8, "steps": 4, "eval_every": 2,
        "lr": 3e-5, "kl_weight": 1.0, "mse_weight": 0.02, "seed": 20260926,
        "max_new_tokens": 8, "checkpoint": str(root / "mps-qwen-phi-train-v2/best.pt"),
        "manifest": str(manifest_path),
        "cases": str(train_path), "source_capture": str(source_capture),
        "dev_source_capture": str(dev_capture),
    }
    sources = {
        "mesh_campaign.py": file_sha(execution),
        "mesh_adapter.py": file_sha(adapter_execution),
        "mesh_architectures.py": file_sha(architectures_execution),
    }
    amendment = json.loads(amendment_path.read_text())
    amendment["frozen_adapter_sha256"] = sources["mesh_adapter.py"]
    amendment["frozen_architectures_sha256"] = sources["mesh_architectures.py"]
    amendment["frozen_campaign_sha256"] = sources["mesh_campaign.py"]
    write_json(amendment_path, amendment)
    write_json(run / "config.json", {
        "arguments": arguments, "models": models, "manifest_sha256": file_sha(manifest_path),
        "execution_sources": sources, "quality_certified": False,
    })
    write_json(root / "multiquery-memory4-train-v1-launch.json", {
        "execution_probe": False, "output": str(run),
        "hypothesis_sha256": file_sha(hypothesis_path),
        "memory_amendment_sha256": file_sha(amendment_path),
    })
    provenance = {
        "source_identity": "qwen@rev", "target_identity": "phi@rev",
        "source_artifacts_sha256": "source-artifacts", "target_artifacts_sha256": "target-artifacts",
        "train_cases_sha256": SCORER.digest(train_cases), "dev_cases_sha256": SCORER.digest(dev_cases),
        "parent_checkpoint_sha256": "parent-checkpoint", "native_model_weights_frozen": True,
        "execution_sources": sources,
        "source_capture_lineage": {"cases_sha256": file_sha(train_path)},
        "dev_source_capture_lineage": {"cases_sha256": file_sha(dev_path)},
        "target_supervision": {"mode": "online", "dtype": "float16", "attention": "eager"},
        "training_schedule": {"query_objective": {
            "queries_per_prefix": 8, "query_reduction": "equal_query_mean",
            "prefix_mse_applications_per_step": 1, "mapped_graph_recomputed_per_query": True,
        }},
    }
    for step in steps:
        write_evaluation(run, step, improved=step > 0)
        checkpoint = run / ("initial.pt" if step == 0 else f"step-{step:05d}.pt")
        torch.save({"step": step, "quality_certified": False, "provenance": provenance,
                    "state_dict": {"small": torch.zeros(1)}}, checkpoint)
    if complete:
        write_json(run / "DONE.json", {"finished": 1.0, "quality_certified": False})
    return root, run


def test_active_contiguous_prefix_waits_without_promotion(tmp_path):
    root, run = make_fixture(tmp_path)
    result = SCORER.score(root, run, write=False)
    assert not result["run_complete"]
    assert result["eligible_promotion_steps"] == [2]
    assert result["promotion_candidate_step"] is None
    assert result["decision"] == "continue current schedule"


def test_failed_run_cannot_promote(tmp_path):
    root, run = make_fixture(tmp_path, steps=(0, 2, 4), complete=True)
    write_json(run / "FAILED.json", {"error": "preserved execution failure"})
    with pytest.raises(ValueError, match="run failed"):
        SCORER.score(root, run, write=False)


def test_completed_full_schedule_promotes_and_validates_metadata(tmp_path):
    root, run = make_fixture(tmp_path, steps=(0, 2, 4), complete=True)
    result = SCORER.score(root, run, write=False)
    assert result["run_complete"]
    assert result["promotion_candidate_step"] == 2
    assert result["quality_certified"] is False
    assert result["memory_amendment_sha256"] == file_sha(root / "multiquery-memory4-amendment.json")
    assert result["mesh_adapter_sha256"] == file_sha(run / "execution-mesh_adapter.py")
    assert result["mesh_architectures_sha256"] == file_sha(
        run / "execution-mesh_architectures.py"
    )
    assert result["mesh_campaign_sha256"] == file_sha(run / "execution-mesh_campaign.py")


def test_completed_run_rejects_missing_scheduled_evaluation(tmp_path):
    root, run = make_fixture(tmp_path, steps=(0, 4), complete=True)
    with pytest.raises(ValueError, match="contiguous scheduled prefix"):
        SCORER.score(root, run, write=False)


def test_rejects_nonfinite_nll_and_non_boolean_correctness(tmp_path):
    root, run = make_fixture(tmp_path)
    path = run / "dev-step-00002.jsonl"
    evidence = [json.loads(line) for line in path.read_text().splitlines()]
    evidence[-1]["nll_delta"] = float("nan")
    path.write_text("".join(json.dumps(row) + "\n" for row in evidence))
    with pytest.raises(ValueError, match="non-finite JSON"):
        SCORER.score(root, run, write=False)

    root, run = make_fixture(tmp_path / "bool")
    path = run / "dev-step-00002.jsonl"
    evidence = [json.loads(line) for line in path.read_text().splitlines()]
    evidence[0]["mapped_correct"] = 1
    path.write_text("".join(json.dumps(row) + "\n" for row in evidence))
    with pytest.raises(ValueError, match="mapped_correct must be a boolean"):
        SCORER.score(root, run, write=False)


def test_rejects_inventory_and_source_only_trace_changes(tmp_path):
    root, run = make_fixture(tmp_path)
    path = run / "dev-step-00002.jsonl"
    evidence = [json.loads(line) for line in path.read_text().splitlines()]
    evidence[0]["category"] = "natural"
    path.write_text("".join(json.dumps(row) + "\n" for row in evidence))
    with pytest.raises(ValueError, match="inventory changed"):
        SCORER.score(root, run, write=False)

    root, run = make_fixture(tmp_path / "trace")
    path = run / "dev-step-00002.jsonl"
    evidence = [json.loads(line) for line in path.read_text().splitlines()]
    evidence[0]["mapped"]["forward_trace"][0]["prefix_tokens_forwarded"] = 1
    path.write_text("".join(json.dumps(row) + "\n" for row in evidence))
    with pytest.raises(ValueError, match="source-only receiver contract"):
        SCORER.score(root, run, write=False)

@pytest.mark.parametrize("tamper", ["launch", "config", "source"])
def test_rejects_provenance_and_execution_source_tampering(tmp_path, tamper):
    root, run = make_fixture(tmp_path)
    if tamper == "launch":
        launch = json.loads((root / "multiquery-memory4-train-v1-launch.json").read_text())
        launch["hypothesis_sha256"] = "wrong"
        write_json(root / "multiquery-memory4-train-v1-launch.json", launch)
        message = "current hypothesis"
    elif tamper == "config":
        config = json.loads((run / "config.json").read_text())
        config["arguments"]["queries_per_prefix"] = 1
        write_json(run / "config.json", config)
        message = "queries_per_prefix"
    else:
        (run / "execution-mesh_campaign.py").write_text("# changed\n")
        message = "execution source hash mismatch"
    with pytest.raises(ValueError, match=message):
        SCORER.score(root, run, write=False)


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("launch_amendment", "current memory amendment"),
        ("amendment_hypothesis", "scientific hypothesis"),
        ("adapter_config", "memory amendment adapter"),
        ("adapter_file", "execution source hash mismatch: mesh_adapter.py"),
        ("architectures_amendment", "memory amendment architectures"),
        ("architectures_config", "memory amendment architectures"),
        ("architectures_file", "execution source hash mismatch: mesh_architectures.py"),
        ("campaign_amendment", "memory amendment campaign"),
        ("campaign_config", "memory amendment campaign"),
        ("campaign_file", "execution source hash mismatch: mesh_campaign.py"),
    ],
)
def test_rejects_memory_amendment_and_adapter_tampering(tmp_path, tamper, message):
    root, run = make_fixture(tmp_path)
    launch_path = root / "multiquery-memory4-train-v1-launch.json"
    amendment_path = root / "multiquery-memory4-amendment.json"
    if tamper == "launch_amendment":
        launch = json.loads(launch_path.read_text())
        launch["memory_amendment_sha256"] = "0" * 64
        write_json(launch_path, launch)
    elif tamper == "amendment_hypothesis":
        amendment = json.loads(amendment_path.read_text())
        amendment["scientific_hypothesis_sha256"] = "0" * 64
        write_json(amendment_path, amendment)
        launch = json.loads(launch_path.read_text())
        launch["memory_amendment_sha256"] = file_sha(amendment_path)
        write_json(launch_path, launch)
    elif tamper == "adapter_config":
        config_path = run / "config.json"
        config = json.loads(config_path.read_text())
        config["execution_sources"]["mesh_adapter.py"] = "0" * 64
        write_json(config_path, config)
    elif tamper == "adapter_file":
        (run / "execution-mesh_adapter.py").write_text("# tampered adapter\n")
    elif tamper == "architectures_amendment":
        amendment = json.loads(amendment_path.read_text())
        amendment["frozen_architectures_sha256"] = "0" * 64
        write_json(amendment_path, amendment)
        launch = json.loads(launch_path.read_text())
        launch["memory_amendment_sha256"] = file_sha(amendment_path)
        write_json(launch_path, launch)
    elif tamper == "architectures_config":
        config_path = run / "config.json"
        config = json.loads(config_path.read_text())
        config["execution_sources"]["mesh_architectures.py"] = "0" * 64
        write_json(config_path, config)
    elif tamper == "architectures_file":
        (run / "execution-mesh_architectures.py").write_text(
            "# tampered architectures\n"
        )
    elif tamper == "campaign_amendment":
        amendment = json.loads(amendment_path.read_text())
        amendment["frozen_campaign_sha256"] = "0" * 64
        write_json(amendment_path, amendment)
        launch = json.loads(launch_path.read_text())
        launch["memory_amendment_sha256"] = file_sha(amendment_path)
        write_json(launch_path, launch)
    elif tamper == "campaign_config":
        config_path = run / "config.json"
        config = json.loads(config_path.read_text())
        config["execution_sources"]["mesh_campaign.py"] = "0" * 64
        write_json(config_path, config)
    else:
        (run / "execution-mesh_campaign.py").write_text("# tampered campaign\n")
    with pytest.raises(ValueError, match=message):
        SCORER.score(root, run, write=False)
