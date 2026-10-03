"""Independent metadata evaluator for the frozen latent-bottleneck probe."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping


FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
RESULT_SCHEMA = "qwen-phi-latent-bottleneck-probe-result/v1"
COMPARISON_SCHEMA = "qwen-phi-latent-bottleneck-probe-comparison/v1"
ARMS = {
    "latent",
    "uncompressed",
    "anchor",
    "projected",
    "within_document_rotation",
    "geometry_moment_uncompressed",
    "fit_mean_control",
}
RIDGE_ARMS = ARMS - {"fit_mean_control"}
TREATED = (
    3,
    4,
    5,
    6,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    28,
    29,
    30,
)


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def load(path: Path) -> Any:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular evidence: {path}")
    return json.loads(path.read_text())


def publish(path: Path, value: Mapping[str, Any]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} is not numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} is nonfinite")
    return result


def exact_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(f"{label} publication flags changed")


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def replay_binding(local_path: Path, remote_path: Path) -> dict[str, Any]:
    """Bind retrieved bytes while retaining the producer's remote path identity."""

    return {
        "path": str(remote_path),
        "bytes": local_path.stat().st_size,
        "sha256": sha256(local_path),
    }


def local_input(protocol_path: Path, record: Mapping[str, Any]) -> Path:
    if set(record) != {"path", "bytes", "sha256"}:
        raise ValueError("input binding fields changed")
    name = Path(str(record["path"])).name
    candidates = (
        protocol_path.parent / "upload-v1" / name,
        protocol_path.parent / name,
    )
    for candidate in candidates:
        if (
            candidate.is_file()
            and candidate.stat().st_size == record["bytes"]
            and sha256(candidate) == record["sha256"]
        ):
            return candidate
    raise ValueError(f"local bound input is unavailable: {name}")


def validate_protocol(
    protocol: Mapping[str, Any], protocol_path: Path, expected_sha: str
) -> None:
    if sha256(protocol_path) != expected_sha:
        raise ValueError("protocol digest changed")
    if (
        protocol.get("schema") != "qwen-phi-latent-bottleneck-probe-protocol/v1"
        or protocol.get("worker_id") != "gh200"
        or protocol.get("splits")
        != {"fit": 32, "selection": 32, "validation": 64, "samples_per_document": 8}
        or protocol.get("math")
        != {
            "ridge_fraction": 0.01,
            "bootstrap_seed": 2026100209,
            "bootstrap_samples": 10000,
            "projection_seed": 2026100210,
            "projection_rank": 256,
        }
        or protocol.get("flags") != FLAGS
    ):
        raise ValueError("frozen protocol contract changed")
    for record in protocol.get("code", {}).values():
        local_input(protocol_path, record)
    for record in protocol.get("inputs", {}).values():
        local_input(protocol_path, record)


def validate_score(
    score: Mapping[str, Any], documents: int, samples: int, label: str
) -> None:
    required = {
        "documents",
        "samples_per_document",
        "sse",
        "total",
        "pooled_r2",
        "document_r2",
        "article_macro_r2",
    }
    if (
        set(score) != required
        or score["documents"] != documents
        or score["samples_per_document"] != 8
    ):
        raise ValueError(f"{label} score schema changed")
    rows = score["document_r2"]
    if not isinstance(rows, list) or len(rows) != documents:
        raise ValueError(f"{label} document scores changed")
    values = [finite_number(value, label) for value in rows]
    sse = finite_number(score["sse"], label)
    total = finite_number(score["total"], label)
    pooled = finite_number(score["pooled_r2"], label)
    macro = finite_number(score["article_macro_r2"], label)
    if (
        total <= 0
        or sse < 0
        or not math.isclose(pooled, 1.0 - sse / total, abs_tol=1e-10)
    ):
        raise ValueError(f"{label} pooled score arithmetic changed")
    if not math.isclose(macro, math.fsum(values) / documents, abs_tol=1e-12):
        raise ValueError(f"{label} article macro changed")
    if documents * 8 != samples:
        raise ValueError(f"{label} sample count changed")


def validate_ridge_arm(
    arm: Mapping[str, Any], fit_docs: int, eval_docs: int, label: str
) -> None:
    if set(arm) != {
        "fit_samples",
        "eval_samples",
        "target_width",
        "target_fit_mean_finite",
        "kernel",
        "fit",
        "eval",
        "features",
    }:
        raise ValueError(f"{label} arm schema changed")
    fit_samples, eval_samples = fit_docs * 8, eval_docs * 8
    if (
        arm["fit_samples"] != fit_samples
        or arm["eval_samples"] != eval_samples
        or arm["target_width"] != 3072
        or arm["target_fit_mean_finite"] is not True
    ):
        raise ValueError(f"{label} arm geometry changed")
    kernel = arm["kernel"]
    kernel_keys = {
        "samples",
        "trace",
        "mean_diagonal",
        "eigenvalues",
        "numerical_rank",
        "effective_rank",
        "ridge_effective_degrees_of_freedom",
        "regularized_condition_number",
        "ridge_lambda",
        "ridge_fraction",
    }
    if (
        set(kernel) != kernel_keys
        or kernel["samples"] != fit_samples
        or kernel["ridge_fraction"] != 0.01
    ):
        raise ValueError(f"{label} kernel schema changed")
    eigenvalues = kernel["eigenvalues"]
    if not isinstance(eigenvalues, list) or len(eigenvalues) != fit_samples:
        raise ValueError(f"{label} eigenspectrum changed")
    eigenvalues_finite = [finite_number(value, label) for value in eigenvalues]
    eigen_tolerance = (
        fit_samples
        * float.fromhex("0x1.0000000000000p-52")
        * max(abs(value) for value in eigenvalues_finite)
    )
    if min(eigenvalues_finite) < -eigen_tolerance:
        raise ValueError(f"{label} eigenspectrum changed")
    trace = finite_number(kernel["trace"], label)
    diagonal = finite_number(kernel["mean_diagonal"], label)
    ridge = finite_number(kernel["ridge_lambda"], label)
    recomputed_trace = math.fsum(eigenvalues_finite)
    if (
        trace <= 0
        or not math.isclose(trace, recomputed_trace, rel_tol=1e-12, abs_tol=1e-9)
        or not math.isclose(diagonal, trace / fit_samples, abs_tol=1e-10)
        or not math.isclose(ridge, 0.01 * diagonal, abs_tol=1e-10)
    ):
        raise ValueError(f"{label} ridge arithmetic changed")
    if (
        type(kernel["numerical_rank"]) is not int
        or not 0 < kernel["numerical_rank"] <= fit_samples
    ):
        raise ValueError(f"{label} numerical rank changed")
    squared_trace = math.fsum(value * value for value in eigenvalues_finite)
    expected_diagnostics = {
        "effective_rank": trace * trace / squared_trace,
        "ridge_effective_degrees_of_freedom": math.fsum(
            value / (value + ridge) for value in eigenvalues_finite
        ),
        "regularized_condition_number": (max(eigenvalues_finite) + ridge)
        / (min(eigenvalues_finite) + ridge),
    }
    for key, expected in expected_diagnostics.items():
        actual = finite_number(kernel[key], label)
        if actual <= 0 or not math.isclose(
            actual, expected, rel_tol=1e-12, abs_tol=1e-10
        ):
            raise ValueError(f"{label} kernel diagnostic changed")
    for split, documents, samples in (
        ("fit", fit_docs, fit_samples),
        ("eval", eval_docs, eval_samples),
    ):
        if set(arm[split]) != {"k", "v"}:
            raise ValueError(f"{label} K/V inventory changed")
        for channel in ("k", "v"):
            validate_score(
                arm[split][channel], documents, samples, f"{label}.{split}.{channel}"
            )
    features = arm["features"]
    if set(features) != {
        "blocks",
        "block_widths",
        "combined_width",
        "projected_width",
        "scale_floor",
        "fit_only_normalization",
        "minimum_scales",
        "maximum_scales",
    }:
        raise ValueError(f"{label} feature schema changed")
    if (
        features.get("fit_only_normalization") is not True
        or features.get("scale_floor") != 1e-6
        or type(features.get("blocks")) is not int
        or features["blocks"] <= 0
        or len(features.get("block_widths", [])) != features["blocks"]
        or len(features.get("minimum_scales", [])) != features["blocks"]
        or len(features.get("maximum_scales", [])) != features["blocks"]
        or sum(features["block_widths"]) != features["combined_width"]
    ):
        raise ValueError(f"{label} normalization changed")
    for minimum, maximum in zip(
        features["minimum_scales"], features["maximum_scales"], strict=True
    ):
        if (
            finite_number(minimum, label) < 1e-6
            or finite_number(maximum, label) < minimum
        ):
            raise ValueError(f"{label} feature scales changed")


def validate_fit_mean(value: Mapping[str, Any], documents: int, label: str) -> None:
    if set(value) != {"k", "v"}:
        raise ValueError(f"{label} fit-mean channels changed")
    for channel in ("k", "v"):
        row = value[channel]
        if (
            set(row) != {"documents", "sse", "total", "pooled_r2", "article_macro_r2"}
            or row["documents"] != documents
        ):
            raise ValueError(f"{label} fit-mean schema changed")
        if (
            finite_number(row["sse"], label) <= 0
            or row["sse"] != row["total"]
            or row["pooled_r2"] != 0.0
            or row["article_macro_r2"] != 0.0
        ):
            raise ValueError(f"{label} fit-mean arithmetic changed")


def validate_layers(records: Any, fit_docs: int, eval_docs: int, label: str) -> None:
    if not isinstance(records, list) or len(records) != 32:
        raise ValueError(f"{label} layer inventory changed")
    untreated = {0, 1, 2, 7, 8, 27, 31}
    for layer, record in enumerate(records):
        if set(record) != ARMS:
            raise ValueError(f"{label} control inventory changed")
        for arm in RIDGE_ARMS:
            validate_ridge_arm(
                record[arm], fit_docs, eval_docs, f"{label}.{layer}.{arm}"
            )
        validate_fit_mean(record["fit_mean_control"], eval_docs, f"{label}.{layer}")
        uncompressed_width = record["uncompressed"]["features"]["combined_width"]
        expected_width = 4096 if layer in untreated else 6144
        if (
            uncompressed_width != expected_width
            or record["within_document_rotation"]["features"]["combined_width"]
            != expected_width
        ):
            raise ValueError(f"{label} raw feature width changed")
        if (
            record["latent"]["features"]["combined_width"] != 256
            or record["anchor"]["features"]["combined_width"] != 2048
            or record["projected"]["features"]["projected_width"] != 256
        ):
            raise ValueError(f"{label} fixed feature geometry changed")


def independent_gate(records: list[Mapping[str, Any]], torch: Any) -> dict[str, Any]:
    k = torch.tensor(
        [
            [
                records[layer]["uncompressed"]["eval"]["k"]["document_r2"][doc]
                - records[layer]["latent"]["eval"]["k"]["document_r2"][doc]
                for layer in TREATED
            ]
            for doc in range(len(records[0]["latent"]["eval"]["k"]["document_r2"]))
        ],
        dtype=torch.float64,
    )
    v = torch.tensor(
        [
            [
                records[layer]["uncompressed"]["eval"]["v"]["document_r2"][doc]
                - records[layer]["latent"]["eval"]["v"]["document_r2"][doc]
                for layer in TREATED
            ]
            for doc in range(len(records[0]["latent"]["eval"]["v"]["document_r2"]))
        ],
        dtype=torch.float64,
    )
    layer_k, layer_v = k.mean(0), v.mean(0)
    document_joint = 0.5 * (k.mean(1) + v.mean(1))
    generator = torch.Generator(device="cpu").manual_seed(2026100209)
    indices = torch.randint(0, k.shape[0], (10000, k.shape[0]), generator=generator)
    means = document_joint[indices].mean(1)
    lower, upper = torch.quantile(
        means, torch.tensor([0.025, 0.975], dtype=torch.float64)
    )
    mean_k, mean_v = float(layer_k.mean()), float(layer_v.mean())
    joint = int(((layer_k > 0) & (layer_v > 0)).sum())
    lower_value, upper_value = float(lower), float(upper)
    return {
        "documents": int(k.shape[0]),
        "treated_layers": 25,
        "mean_k_gain": mean_k,
        "mean_v_gain": mean_v,
        "joint_strictly_improved_layers": joint,
        "paired_document_bootstrap": {
            "seed": 2026100209,
            "samples": 10000,
            "confidence": 0.95,
            "mean": float(document_joint.mean()),
            "lower": lower_value,
            "upper": upper_value,
        },
        "criteria": {
            "mean_k_at_least_0_02": mean_k >= 0.02,
            "mean_v_at_least_0_02": mean_v >= 0.02,
            "bootstrap_lower_strictly_positive": lower_value > 0,
            "joint_layers_at_least_16_of_25": joint >= 16,
        },
        "passed": mean_k >= 0.02 and mean_v >= 0.02 and lower_value > 0 and joint >= 16,
    }


def same_numbers(left: Any, right: Any) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(
            same_numbers(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            same_numbers(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, float) or isinstance(right, float):
        if (
            isinstance(left, bool)
            or isinstance(right, bool)
            or not isinstance(left, (int, float))
            or not isinstance(right, (int, float))
        ):
            return False
        return math.isclose(float(left), float(right), rel_tol=0, abs_tol=1e-12)
    return left == right


def validate_resources(
    rows: Any, protocol: Mapping[str, Any], pid: int
) -> dict[str, int]:
    stages = [
        "configured",
        *[f"extraction-{index}" for index in range(1, 129)],
        *[f"layer-{index}" for index in range(32)],
    ]
    if not isinstance(rows, list) or [row.get("stage") for row in rows] != stages:
        raise ValueError("resource observation stages changed")
    cuda = protocol["cuda"]
    maxima = {
        key: 0
        for key in (
            "process_bytes",
            "host_rss_bytes",
            "allocated_bytes",
            "reserved_bytes",
            "peak_reserved_bytes",
        )
    }
    for row in rows:
        if (
            set(row)
            != {
                "stage",
                "owners",
                "protected_pid_present",
                "foreign_owner_present",
                *maxima,
            }
            or row["protected_pid_present"] is not True
            or row["foreign_owner_present"] is not False
        ):
            raise ValueError("resource observation schema changed")
        owners = row["owners"]
        if not isinstance(owners, list) or Counter(
            owner.get("pid") for owner in owners
        ) != Counter({pid: 1, cuda["protected_pid"]: 1}):
            raise ValueError("resource owner isolation changed")
        for owner in owners:
            if (
                set(owner) != {"gpu_uuid", "pid", "memory_mib"}
                or owner["gpu_uuid"] != cuda["gpu_uuid"]
                or type(owner["memory_mib"]) is not int
                or owner["memory_mib"] < 0
            ):
                raise ValueError("resource owner record changed")
        for key in maxima:
            if type(row[key]) is not int or row[key] < 0:
                raise ValueError("resource measurement changed")
            maxima[key] = max(maxima[key], row[key])
        if (
            row["process_bytes"] > cuda["process_ceiling_bytes"]
            or row["host_rss_bytes"] > cuda["host_rss_ceiling_bytes"]
            or row["peak_reserved_bytes"] > cuda["allocator_limit_bytes"]
        ):
            raise ValueError("resource ceiling exceeded")
    return maxima


def validate_lifecycle(
    run: Path, expected_run: Path, protocol_sha: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    parent = run.parent
    for failure in (run / "FAILED.json", parent / "dispatch-failed.json"):
        if failure.exists():
            raise ValueError(f"failure marker present: {failure}")
    result_path = run / "result.json"
    result = load(result_path)
    started, work = load(run / "RUN.json"), load(run / "WORK-COMPLETE.json")
    cleanup = load(run / "cleanup.json")
    launch, monitor, exited, dispatch = (
        load(parent / name)
        for name in ("launch.json", "monitor-launch.json", "exit.json", "dispatch.json")
    )
    for label, value in (
        ("result", result),
        ("RUN", started),
        ("WORK", work),
        ("launch", launch),
        ("monitor", monitor),
        ("exit", exited),
        ("dispatch", dispatch),
    ):
        exact_flags(value, label)
    pid, monitor_pid = started.get("pid"), launch.get("monitor_pid")
    if (
        type(pid) is not int
        or type(monitor_pid) is not int
        or pid <= 0
        or monitor_pid <= 0
    ):
        raise ValueError("lifecycle PID changed")
    if (
        launch.get("pid") != pid
        or exited.get("pid") != pid
        or monitor.get("monitor_pid") != monitor_pid
    ):
        raise ValueError("lifecycle PID links changed")
    if any(
        value.get("protocol_sha256") != protocol_sha
        for value in (result, started, work, dispatch)
    ):
        raise ValueError("lifecycle protocol links changed")
    if (
        work.get("result") != replay_binding(result_path, expected_run / "result.json")
        or work.get("cleanup")
        != replay_binding(run / "cleanup.json", expected_run / "cleanup.json")
        or work.get("exit_status") != 0
    ):
        raise ValueError("WORK bindings changed")
    if cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
        raise ValueError("strict-zero cleanup changed")
    if (
        exited.get("returncode") != 0
        or exited.get("timed_out") is not False
        or exited.get("signals_received") != []
        or exited.get("error") is not None
    ):
        raise ValueError("outer exit changed")
    return result, {"pid": pid, "monitor_pid": monitor_pid}


def evaluate(
    run: Path, protocol_path: Path, protocol_sha: str, torch: Any
) -> dict[str, Any]:
    protocol = load(protocol_path)
    validate_protocol(protocol, protocol_path, protocol_sha)
    expected_run = Path(str(protocol["output_root"])) / "run-v1"
    result, lifecycle = validate_lifecycle(run, expected_run, protocol_sha)
    expected_top = {
        "schema",
        "protocol_sha256",
        "cases",
        "selection",
        "outer",
        "classification",
        "training_performed",
        "model_loaded",
        "projection",
        "resource_observations",
        *FLAGS,
    }
    if (
        set(result) != expected_top
        or result["schema"] != RESULT_SCHEMA
        or result["cases"] != 128
        or result["training_performed"] is not False
        or result["model_loaded"] is not False
    ):
        raise ValueError("result contract changed")
    exact_flags(result, "result")
    cases = load(local_input(protocol_path, protocol["inputs"]["cases"]))["edges"][
        "qwen3_to_phi3"
    ]["cases"]
    if (
        len(cases) != 128
        or Counter(case["audit_split"] for case in cases)
        != Counter({"fit": 32, "selection": 32, "validation": 64})
        or any(len(case["probe_positions"]) != 8 for case in cases)
    ):
        raise ValueError("case split inventory changed")
    validate_layers(result["selection"], 32, 32, "selection")
    validate_layers(result["outer"], 64, 64, "outer")
    projection = result["projection"]
    expected_projection = {
        "seed": 2026100210,
        "shape": [6144, 256],
        "dtype": "torch.float64",
        "created_before_target_load": True,
    }
    if (
        not isinstance(projection, dict)
        or {key: projection.get(key) for key in expected_projection}
        != expected_projection
        or set(projection) != {*expected_projection, "sha256"}
        or not isinstance(projection.get("sha256"), str)
        or len(projection["sha256"]) != 64
        or any(
            character not in "0123456789abcdef" for character in projection["sha256"]
        )
    ):
        raise ValueError("fixed projection changed")
    selection = independent_gate(result["selection"], torch)
    outer = independent_gate(result["outer"], torch)
    supported = selection["passed"] is True and outer["passed"] is True
    independent = {
        "selection": selection,
        "outer": outer,
        "classification": "LATENT_BOTTLENECK_LINEAR_SIGNAL"
        if supported
        else "LATENT_BOTTLENECK_LINEAR_SIGNAL_NOT_SUPPORTED",
        **FLAGS,
    }
    if not same_numbers(result["classification"], independent):
        raise ValueError("producer classification differs from independent replay")
    maxima = validate_resources(
        result["resource_observations"], protocol, lifecycle["pid"]
    )
    return {
        "schema": COMPARISON_SCHEMA,
        "protocol": binding(protocol_path),
        "result": binding(run / "result.json"),
        "run": str(run),
        "cases": 128,
        "split_counts": {"fit": 32, "selection": 32, "validation": 64},
        "layers": 32,
        "controls": sorted(ARMS),
        "independent_replay": independent,
        "maximum_resources": maxima,
        "strict_zero": True,
        "execution_valid": True,
        **FLAGS,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    import torch

    value = evaluate(
        arguments.run, arguments.protocol, arguments.protocol_sha256, torch
    )
    publish(arguments.output, value)
    print(
        json.dumps(
            {
                "output": str(arguments.output),
                "classification": value["independent_replay"]["classification"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
