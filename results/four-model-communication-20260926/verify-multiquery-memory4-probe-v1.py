"""Verify the execution probe without using its quality outcomes for promotion."""

import hashlib
import json
import math
from pathlib import Path
import statistics

BASE = Path(__file__).resolve().parent
RUN = BASE / "mps-qwen-phi-multiquery-memory4-probe-v1"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def strict_trace(trace, prefix=None, inputs=None):
    assert trace["cache_present"] is True
    assert trace["used_native_prefix"] is False
    assert trace["generated_native_prefix"] is False
    assert trace["prefix_tokens_forwarded"] == 0
    assert trace["cache_seq_length"] > 0
    if prefix is not None:
        assert trace["cache_seq_length"] == prefix
    if inputs is not None:
        assert trace["input_tokens"] == inputs


launch_path = BASE / "multiquery-memory4-probe-v1-launch.json"
launch = json.loads(launch_path.read_text())
assert launch["output"] == str(RUN)
assert launch["prelaunch_sha256"] == sha(
    BASE / "multiquery-memory4-prelaunch-verification.json"
)
assert launch["launcher_sha256"] == sha(BASE / "run-multiquery-memory4-v1.py")
ready = json.loads(
    (BASE / "multiquery-memory4-prelaunch-verification.json").read_text()
)
assert ready["passed"] is True
assert ready["quality_certified"] is False
assert ready["amendment_sha256"] == sha(BASE / "multiquery-memory4-amendment.json")
assert ready["selection_sha256"] == sha(
    BASE / "multiquery-memory4-probe-selection.json"
)
for relative, expected_hash in ready["frozen_files"].items():
    assert sha(BASE.parents[1] / relative) == expected_hash, relative
exit_record = json.loads((BASE / "multiquery-memory4-probe-v1-exit.json").read_text())
assert exit_record["exit_code"] == 0
assert exit_record["execution_probe"] is True
assert exit_record["quality_certified"] is False
assert launch["execution_probe"] and not launch["quality_certified"]
assert launch["hypothesis_sha256"] == sha(
    BASE / "iteration-multiquery-v1-hypothesis.json"
)
assert launch["memory_amendment_sha256"] == sha(
    BASE / "multiquery-memory4-amendment.json"
)
assert launch["probe_selection_sha256"] == sha(
    BASE / "multiquery-memory4-probe-selection.json"
)
assert launch["operational_review_sha256"] is None
assert (RUN / "DONE.json").exists() and not (RUN / "FAILED.json").exists()
assert json.loads((RUN / "DONE.json").read_text())["quality_certified"] is False
config = json.loads((RUN / "config.json").read_text())
assert config["quality_certified"] is False
assert config["pid"] == launch["pid"]
amendment = json.loads((BASE / "multiquery-memory4-amendment.json").read_text())
assert amendment["scientific_hypothesis_sha256"] == launch["hypothesis_sha256"]
assert (
    config["execution_sources"]["mesh_adapter.py"] == amendment["frozen_adapter_sha256"]
)
assert (
    config["execution_sources"]["mesh_architectures.py"]
    == amendment["frozen_architectures_sha256"]
)
assert (
    config["execution_sources"]["mesh_campaign.py"]
    == amendment["frozen_campaign_sha256"]
)
a = config["arguments"]
plan = json.loads((BASE / "multiquery-memory4-probe-selection.json").read_text())
memory3_plan = json.loads(
    (BASE / "multiquery-memory3-probe-selection.json").read_text()
)
assert plan["schema"] == "mesh-multiquery-memory4-probe-selection/v1"
assert plan["amendment_sha256"] == launch["memory_amendment_sha256"]
assert plan["adapter_sha256"] == amendment["frozen_adapter_sha256"]
assert plan["architectures_sha256"] == amendment["frozen_architectures_sha256"]
assert plan["campaign_sha256"] == amendment["frozen_campaign_sha256"]
assert plan["reused_memory3_selection_sha256"] == sha(
    BASE / "multiquery-memory3-probe-selection.json"
)
assert plan["capture_reused_without_retokenization_or_copy"] is True
for key in (
    "steps",
    "query_loss_items",
    "expected_steps",
    "selected_case_ids",
    "selected_case_count",
    "complete_visits_per_case",
    "seed",
    "queries_per_prefix",
    "derived_capture_metadata_sha256",
    "exact_metrics",
):
    assert plan[key] == memory3_plan[key], key
capture = BASE / "mps-capture-qwen3-train-multiquery-memory3-probe-v1"
for name, expected_hash in plan["derived_capture_metadata_sha256"].items():
    assert sha(capture / name) == expected_hash
expected_arguments = {
    "manifest": str(BASE / "candidate-v3-frozen-local.json"),
    "mode": "train",
    "output": str(RUN),
    "model": None,
    "source": "qwen3",
    "target": "phi3",
    "cases": str(
        BASE / "mps-capture-qwen3-train-multiquery-memory3-probe-v1/cases.json"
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
    "source_capture": str(BASE / "mps-capture-qwen3-train-multiquery-memory3-probe-v1"),
    "target_capture": None,
    "dev_source_capture": str(BASE / "mps-capture-qwen3-dev-memory-probe-v1"),
    "dev_target_capture": None,
    "target_supervision": "online",
    "switch_target_supervision": True,
    "checkpoint": str(BASE / "mps-qwen-phi-train-v2/best.pt"),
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
    "steps": plan["steps"],
    "eval_every": plan["steps"],
    "lr": 0.00003,
    "mse_weight": 0.02,
    "kl_weight": 1.0,
    "queries_per_prefix": 8,
}
assert a == expected_arguments, "Probe execution arguments differ from frozen contract"
command = launch["command"]
assert command[:4] == [
    str(BASE.parents[1] / "research/kv-transfer/.venv/bin/python"),
    "-u",
    "-m",
    "router.research.real_kv_transfer.mesh_campaign",
]
passed_keys = {
    "manifest",
    "mode",
    "source",
    "target",
    "device",
    "dtype",
    "attention",
    "cases",
    "source_capture",
    "dev_source_capture",
    "target_supervision",
    "switch_target_supervision",
    "checkpoint",
    "adapter_kind",
    "rank",
    "residual_rank",
    "queries_per_prefix",
    "steps",
    "eval_every",
    "max_new_tokens",
    "lr",
    "kl_weight",
    "mse_weight",
    "mps_memory_fraction",
    "mps_empty_cache_every",
    "seed",
    "output",
}
seen = set()
tokens = iter(command[4:])
for option in tokens:
    assert option.startswith("--")
    key = option[2:].replace("-", "_")
    assert key in passed_keys and key not in seen
    seen.add(key)
    expected_value = expected_arguments[key]
    if key == "switch_target_supervision":
        assert expected_value is True
    else:
        value = next(tokens)
        assert type(expected_value)(value) == expected_value
assert seen == passed_keys
for name, expected_hash in config["execution_sources"].items():
    assert sha(RUN / ("execution-" + name)) == expected_hash
training = rows(RUN / "training.jsonl")
assert len(training) == plan["steps"]
query_total = 0
live_deltas = []
for row, expected in zip(training, plan["expected_steps"], strict=True):
    for key in ("step", "case_id", "query_count"):
        assert row[key] == expected[key]
    assert row["training_query_keys"] == expected["query_keys"]
    q = row["query_count"]
    query_total += q
    assert len(row["query_metrics"]) == q
    for key in ("loss", "ce", "kl", "mse", "grad_norm", "step_seconds"):
        assert math.isfinite(row[key])
    assert row["grad_norm"] > 0 and row["step_seconds"] > 0
    assert row["online_teacher_forward_count"] == q
    assert math.isclose(row["ce"], sum(row["query_ce"]) / q, abs_tol=1e-6)
    assert math.isclose(row["kl"], sum(row["query_kl"]) / q, abs_tol=1e-6)
    assert math.isclose(
        row["loss"],
        row["ce"] + a["kl_weight"] * row["kl"] + a["mse_weight"] * row["mse"],
        abs_tol=2e-6,
    )
    for index, metric in enumerate(row["query_metrics"]):
        assert metric["index"] == index
        assert metric["training_query_key"] == expected["query_keys"][index]
        assert all(math.isfinite(metric[k]) for k in ("ce", "kl", "scaled_loss"))
        trace = metric["mapped_forward_trace"]
        if isinstance(trace, list):
            assert len(trace) == 1
            trace = trace[0]
        strict_trace(trace, inputs=metric["suffix_tokens"])
    if q > 1:
        live = [m["mps_allocated_bytes_observed"] for m in row["query_metrics"]]
        live_deltas.append(
            {
                "step": row["step"],
                "case_id": row["case_id"],
                "last_minus_first_bytes": live[-1] - live[0],
                "max_minus_first_bytes": max(live) - live[0],
            }
        )
assert query_total == plan["query_loss_items"]
phase_log = RUN.with_suffix(".log")
phase_events = []
for line in phase_log.read_text().splitlines():
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        continue
    if isinstance(event, dict) and event.get("event") in {
        "query_start",
        "prefix_mse_backward_complete",
        "receiver_backward_complete",
        "train",
    }:
        phase_events.append(event)
event_cursor = 0
for row in training:
    for index in range(row["query_count"]):
        event = phase_events[event_cursor]
        event_cursor += 1
        assert event["event"] == "query_start"
        for key in ("step", "case_id", "query_count"):
            assert event[key] == row[key]
        assert event["query_index"] == index
        if index == 0:
            event = phase_events[event_cursor]
            event_cursor += 1
            assert event["event"] == "prefix_mse_backward_complete"
            for key in ("step", "case_id", "query_count"):
                assert event[key] == row[key]
            assert event["query_index"] == 0 and math.isfinite(event["mse"])
            assert event["mse"] == row["mse"]
        event = phase_events[event_cursor]
        event_cursor += 1
        assert event["event"] == "receiver_backward_complete"
        for key in ("step", "case_id", "query_count"):
            assert event[key] == row[key]
        assert event["query_index"] == index
        assert isinstance(event["mps_allocated_bytes_observed"], int)
        assert isinstance(event["mps_driver_bytes_observed"], int)
        assert event["mps_allocated_bytes_observed"] >= 0
        assert (
            event["mps_driver_bytes_observed"] >= event["mps_allocated_bytes_observed"]
        )
    event = phase_events[event_cursor]
    event_cursor += 1
    assert event["event"] == "train"
    assert {k: v for k, v in event.items() if k not in {"event", "time"}} == row
assert event_cursor == len(phase_events) == 2 * query_total + 2 * len(training)
for step in (0, plan["steps"]):
    development = rows(RUN / f"dev-step-{step:05d}.jsonl")
    assert len(development) == 8 and len({r["case_id"] for r in development}) == 8
    for row in development:
        for call in row["mapped"]["forward_trace"]:
            strict_trace(call)
        if row["category"] == "natural":
            assert (
                row["native"]["scored_tokens"] == row["mapped"]["scored_tokens"] == 64
            )
            assert math.isfinite(row["nll_delta"])
        # Quality scores intentionally do not determine execution success.
files = [
    RUN / name
    for name in (
        "config.json",
        "DONE.json",
        "training.jsonl",
        "training-coverage.json",
        "dev-step-00000.jsonl",
        f"dev-step-{plan['steps']:05d}.jsonl",
        f"step-{plan['steps']:05d}.pt",
    )
]
files += [
    phase_log,
    launch_path,
    BASE / "multiquery-memory4-probe-v1-exit.json",
    BASE / "multiquery-memory4-prelaunch-verification.json",
    BASE / "multiquery-memory3-probe-selection.json",
    BASE / "iteration-multiquery-v1-hypothesis.json",
    BASE / "multiquery-memory4-amendment.json",
    BASE / "multiquery-memory4-probe-selection.json",
    Path(__file__),
]
result = {
    "execution_passed": True,
    "quality_certified": False,
    "checkpoint_promotion_allowed": False,
    "memory_amendment_sha256": sha(BASE / "multiquery-memory4-amendment.json"),
    "adapter_sha256": amendment["frozen_adapter_sha256"],
    "architectures_sha256": amendment["frozen_architectures_sha256"],
    "campaign_sha256": amendment["frozen_campaign_sha256"],
    "completed_steps": len(training),
    "query_loss_items": query_total,
    "mapped_query_forwards_verified": query_total,
    "query_start_events_verified": query_total,
    "prefix_mse_backward_complete_events_verified": len(training),
    "receiver_backward_complete_events_verified": query_total,
    "native_teacher_work_repeated_for_each_query": True,
    "median_step_seconds": statistics.median(r["step_seconds"] for r in training),
    "maximum_step_seconds": max(r["step_seconds"] for r in training),
    "maximum_observed_query_driver_bytes": max(
        r["mps_query_driver_bytes_observed_max"] for r in training
    ),
    "maximum_driver_bytes_after_cleanup": max(
        r["mps_driver_bytes_after_cleanup"] for r in training
    ),
    "observed_live_allocation_query_deltas": live_deltas,
    "measurements_are_not_peak_memory": True,
    "file_sha256": {str(p.relative_to(BASE)): sha(p) for p in files},
    "decision": "Execution validated only. Full experiment must restart from original V2 warmstart; ignore all probe checkpoints.",
}
(BASE / "multiquery-memory4-probe-v1-result.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
print(json.dumps(result, indent=2))
