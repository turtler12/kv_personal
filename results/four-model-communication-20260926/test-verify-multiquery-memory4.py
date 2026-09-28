import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).with_name("verify-multiquery-memory4-probe-v1.py")
LAUNCHER = Path(__file__).with_name("run-multiquery-memory4-v1.py")


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trace() -> dict[str, object]:
    return {
        "cache_present": True,
        "used_native_prefix": False,
        "generated_native_prefix": False,
        "prefix_tokens_forwarded": 0,
        "cache_seq_length": 12,
        "input_tokens": 3,
    }


def training_row() -> dict[str, object]:
    metrics = [
        {
            "index": index,
            "training_query_key": key,
            "ce": ce,
            "kl": kl,
            "scaled_loss": scaled,
            "suffix_tokens": 3,
            "mapped_forward_trace": trace(),
            "mps_allocated_bytes_observed": 100 + index,
        }
        for index, (key, ce, kl, scaled) in enumerate(
            (("first", 1.0, 2.0, 1.6), ("second", 3.0, 4.0, 3.5))
        )
    ]
    return {
        "step": 1,
        "case_id": "case-a",
        "query_count": 2,
        "training_query_keys": ["first", "second"],
        "query_metrics": metrics,
        "query_ce": [1.0, 3.0],
        "query_kl": [2.0, 4.0],
        "loss": 5.1,
        "ce": 2.0,
        "kl": 3.0,
        "mse": 5.0,
        "grad_norm": 1.0,
        "step_seconds": 2.0,
        "online_teacher_forward_count": 2,
        "mps_query_allocated_bytes_observed_max": 101,
        "mps_query_driver_bytes_observed_max": 120,
        "mps_driver_bytes_after_cleanup": 90,
    }


def development_rows() -> list[dict[str, object]]:
    rows = []
    for index in range(8):
        row: dict[str, object] = {
            "case_id": f"dev-{index}",
            "category": "natural" if index == 0 else "lookup",
            "mapped": {"forward_trace": [trace()]},
        }
        if index == 0:
            row.update(
                native={"scored_tokens": 64},
                mapped={"forward_trace": [trace()], "scored_tokens": 64},
                nll_delta=0.25,
            )
        rows.append(row)
    return rows


def make_fixture(tmp_path: Path, tamper: str | None = None) -> Path:
    base = tmp_path / "results/four-model-communication-20260926"
    root = tmp_path
    run = base / "mps-qwen-phi-multiquery-memory4-probe-v1"
    run.mkdir(parents=True)
    script = base / SCRIPT.name
    shutil.copyfile(SCRIPT, script)
    launcher = base / LAUNCHER.name
    shutil.copyfile(LAUNCHER, launcher)
    hypothesis = base / "iteration-multiquery-v1-hypothesis.json"
    write_json(hypothesis, {"frozen": True})
    campaign = run / "execution-mesh_campaign.py"
    adapter = run / "execution-mesh_adapter.py"
    architectures = run / "execution-mesh_architectures.py"
    campaign.write_text("# campaign\n")
    adapter.write_text("# adapter\n")
    architectures.write_text("# architectures\n")
    amendment = {
        "scientific_hypothesis_sha256": file_sha(hypothesis),
        "frozen_campaign_sha256": file_sha(campaign),
        "frozen_adapter_sha256": file_sha(adapter),
        "frozen_architectures_sha256": file_sha(architectures),
    }
    amendment_path = base / "multiquery-memory4-amendment.json"
    write_json(amendment_path, amendment)
    launch = {
        "pid": 123,
        "execution_probe": True,
        "quality_certified": False,
        "output": str(run),
        "hypothesis_sha256": file_sha(hypothesis),
        "memory_amendment_sha256": file_sha(amendment_path),
        "prelaunch_sha256": "pending",
        "launcher_sha256": file_sha(launcher),
        "probe_selection_sha256": "pending",
        "operational_review_sha256": None,
    }
    launch_path = base / "multiquery-memory4-probe-v1-launch.json"
    write_json(launch_path, launch)
    write_json(
        base / "multiquery-memory4-probe-v1-exit.json",
        {"exit_code": 0, "execution_probe": True, "quality_certified": False},
    )
    arguments = {
        "manifest": str(base / "candidate-v3-frozen-local.json"),
        "mode": "train",
        "output": str(run),
        "model": None,
        "source": "qwen3",
        "target": "phi3",
        "cases": str(
            base
            / "mps-capture-qwen3-train-multiquery-memory3-probe-v1/cases.json"
        ),
        "per_category": 24,
        "seed": 20260926,
        "records": [8, 16, 32],
        "device": "mps",
        "dtype": "float16",
        "attention": "eager",
        "memory_fraction": 0.3,
        "mps_memory_fraction": 0.75,
        "mps_empty_cache_every": 1,
        "max_new_tokens": 8,
        "controls": False,
        "source_capture": str(
            base / "mps-capture-qwen3-train-multiquery-memory3-probe-v1"
        ),
        "target_capture": None,
        "dev_source_capture": str(
            base / "mps-capture-qwen3-dev-memory-probe-v1"
        ),
        "dev_target_capture": None,
        "target_supervision": "online",
        "switch_target_supervision": True,
        "checkpoint": str(base / "mps-qwen-phi-train-v2/best.pt"),
        "adapter_kind": "position",
        "upgrade_v1": False,
        "upgrade_v2": False,
        "mixer_only_steps": 0,
        "mixer_lr": 0.0001,
        "rank": 256,
        "residual_rank": 64,
        "initialize_documents": 64,
        "initialize_tokens": 8192,
        "ridge": 0.01,
        "steps": 1,
        "eval_every": 1,
        "queries_per_prefix": 8,
        "kl_weight": 1.0,
        "mse_weight": 0.02,
        "lr": 0.00003,
    }
    command_values = {
        "manifest": arguments["manifest"],
        "mode": "train",
        "source": "qwen3",
        "target": "phi3",
        "device": "mps",
        "dtype": "float16",
        "attention": "eager",
        "cases": arguments["cases"],
        "source_capture": arguments["source_capture"],
        "dev_source_capture": arguments["dev_source_capture"],
        "target_supervision": "online",
        "switch_target_supervision": True,
        "checkpoint": arguments["checkpoint"],
        "adapter_kind": "position",
        "rank": 256,
        "residual_rank": 64,
        "queries_per_prefix": 8,
        "steps": 1,
        "eval_every": 1,
        "max_new_tokens": 8,
        "lr": 0.00003,
        "kl_weight": 1.0,
        "mse_weight": 0.02,
        "mps_memory_fraction": 0.75,
        "mps_empty_cache_every": 1,
        "seed": 20260926,
        "output": str(run),
    }
    command = [
        str(root / "research/kv-transfer/.venv/bin/python"),
        "-u",
        "-m",
        "router.research.real_kv_transfer.mesh_campaign",
    ]
    for key, value in command_values.items():
        command.append("--" + key.replace("_", "-"))
        if value is not True:
            command.append(str(value))
    launch["command"] = command
    sources = {
        "mesh_campaign.py": file_sha(campaign),
        "mesh_adapter.py": file_sha(adapter),
        "mesh_architectures.py": file_sha(architectures),
    }
    write_json(
        run / "config.json",
        {
            "pid": 123,
            "arguments": arguments,
            "execution_sources": sources,
            "quality_certified": False,
        },
    )
    write_json(run / "DONE.json", {"quality_certified": False})
    row = training_row()
    (run / "training.jsonl").write_text(json.dumps(row) + "\n")
    write_json(run / "training-coverage.json", {"complete": True})
    (run / "step-00001.pt").write_bytes(b"checkpoint")
    for step in (0, 1):
        (run / f"dev-step-{step:05d}.jsonl").write_text(
            "".join(json.dumps(item) + "\n" for item in development_rows())
        )
    memory3_plan = {
        "steps": 1,
        "query_loss_items": 2,
        "selected_case_ids": ["case-a"],
        "selected_case_count": 1,
        "complete_visits_per_case": 1,
        "seed": 20260926,
        "queries_per_prefix": 8,
        "derived_capture_metadata_sha256": {},
        "exact_metrics": {"synthetic": True},
        "expected_steps": [
            {
                "step": 1,
                "case_id": "case-a",
                "query_count": 2,
                "query_keys": ["first", "second"],
            }
        ],
    }
    memory3_plan_path = base / "multiquery-memory3-probe-selection.json"
    write_json(memory3_plan_path, memory3_plan)
    plan = {
        **memory3_plan,
        "schema": "mesh-multiquery-memory4-probe-selection/v1",
        "amendment_sha256": file_sha(amendment_path),
        "adapter_sha256": sources["mesh_adapter.py"],
        "architectures_sha256": sources["mesh_architectures.py"],
        "campaign_sha256": sources["mesh_campaign.py"],
        "reused_memory3_selection_sha256": file_sha(memory3_plan_path),
        "capture_reused_without_retokenization_or_copy": True,
    }
    selection_path = base / "multiquery-memory4-probe-selection.json"
    write_json(selection_path, plan)
    readiness_path = base / "multiquery-memory4-prelaunch-verification.json"
    write_json(
        readiness_path,
        {
            "passed": True,
            "quality_certified": False,
            "amendment_sha256": file_sha(amendment_path),
            "selection_sha256": file_sha(selection_path),
            "frozen_files": {},
        },
    )
    launch["prelaunch_sha256"] = file_sha(readiness_path)
    launch["probe_selection_sha256"] = file_sha(selection_path)
    write_json(launch_path, launch)
    events = [
        {"event": "query_start", "step": 1, "case_id": "case-a", "query_index": 0, "query_count": 2},
        {"event": "prefix_mse_backward_complete", "step": 1, "case_id": "case-a", "query_index": 0, "query_count": 2, "mse": 5.0},
        {"event": "receiver_backward_complete", "step": 1, "case_id": "case-a", "query_index": 0, "query_count": 2, "mps_allocated_bytes_observed": 100, "mps_driver_bytes_observed": 120},
        {"event": "query_start", "step": 1, "case_id": "case-a", "query_index": 1, "query_count": 2},
        {"event": "receiver_backward_complete", "step": 1, "case_id": "case-a", "query_index": 1, "query_count": 2, "mps_allocated_bytes_observed": 101, "mps_driver_bytes_observed": 121},
        {"event": "train", "time": 1.0, **row},
    ]
    if tamper == "missing_mse":
        del events[1]
    elif tamper == "late_mse":
        events[1], events[2] = events[2], events[1]
    elif tamper == "duplicate_mse":
        events.insert(2, dict(events[1]))
    elif tamper == "missing_receiver":
        del events[2]
    elif tamper == "duplicate_receiver":
        events.insert(3, dict(events[2]))
    elif tamper == "late_receiver":
        events[2], events[3] = events[3], events[2]
    elif tamper == "train_row":
        events[-1]["loss"] = 99.0
    elif tamper == "config_contract":
        config_path = run / "config.json"
        config = json.loads(config_path.read_text())
        config["arguments"]["mps_memory_fraction"] = 1.0
        write_json(config_path, config)
    elif tamper == "command_duplicate":
        launch = json.loads(launch_path.read_text())
        launch["command"].extend(["--seed", "20260926"])
        write_json(launch_path, launch)
    elif tamper == "prelaunch_binding":
        launch = json.loads(launch_path.read_text())
        launch["prelaunch_sha256"] = "0" * 64
        write_json(launch_path, launch)
    elif tamper in {"exit_mode", "exit_certification"}:
        exit_path = base / "multiquery-memory4-probe-v1-exit.json"
        exit_record = json.loads(exit_path.read_text())
        if tamper == "exit_mode":
            exit_record["execution_probe"] = False
        else:
            exit_record["quality_certified"] = True
        write_json(exit_path, exit_record)
    elif tamper == "config_certification":
        config_path = run / "config.json"
        config = json.loads(config_path.read_text())
        config["quality_certified"] = True
        write_json(config_path, config)
    elif tamper == "done_certification":
        write_json(run / "DONE.json", {"quality_certified": True})
    elif tamper in {"adapter_source", "architectures_source", "campaign_source"}:
        name = tamper.removesuffix("_source")
        (run / f"execution-mesh_{name}.py").write_text(f"# tampered {name}\n")
    run.with_suffix(".log").write_text(
        "".join(json.dumps(event) + "\n" for event in events)
    )
    return script


def test_accepts_exact_campaign_phase_journal(tmp_path: Path) -> None:
    script = make_fixture(tmp_path)
    result = subprocess.run(
        [sys.executable, str(script)], text=True, capture_output=True, check=False
    )
    assert result.returncode == 0, result.stderr
    verified = json.loads(
        (script.parent / "multiquery-memory4-probe-v1-result.json").read_text()
    )
    assert verified["query_start_events_verified"] == 2
    assert verified["prefix_mse_backward_complete_events_verified"] == 1
    assert verified["receiver_backward_complete_events_verified"] == 2
    assert verified["adapter_sha256"] == file_sha(
        script.parent / "mps-qwen-phi-multiquery-memory4-probe-v1/execution-mesh_adapter.py"
    )
    assert verified["architectures_sha256"] == file_sha(
        script.parent
        / "mps-qwen-phi-multiquery-memory4-probe-v1/execution-mesh_architectures.py"
    )
    assert verified["campaign_sha256"] == file_sha(
        script.parent / "mps-qwen-phi-multiquery-memory4-probe-v1/execution-mesh_campaign.py"
    )
    assert verified["file_sha256"]["mps-qwen-phi-multiquery-memory4-probe-v1.log"]


@pytest.mark.parametrize(
    "tamper",
    [
        "missing_mse",
        "late_mse",
        "duplicate_mse",
        "missing_receiver",
        "duplicate_receiver",
        "late_receiver",
        "train_row",
        "config_contract",
        "command_duplicate",
        "prelaunch_binding",
        "exit_mode",
        "exit_certification",
        "config_certification",
        "done_certification",
        "adapter_source",
        "architectures_source",
        "campaign_source",
    ],
)
def test_rejects_tampered_campaign_phase_journal(
    tmp_path: Path, tamper: str
) -> None:
    script = make_fixture(tmp_path, tamper)
    result = subprocess.run(
        [sys.executable, str(script)], text=True, capture_output=True, check=False
    )
    assert result.returncode != 0
    assert not (script.parent / "multiquery-memory4-probe-v1-result.json").exists()
