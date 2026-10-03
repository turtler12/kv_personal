"""Independent metadata replay for the Qwen-to-Phi token-alignment probe."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parent
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
RESULT_SCHEMA = "qwen-phi-token-alignment-probe-result/v1"
COMPARISON_SCHEMA = "qwen-phi-token-alignment-probe-comparison/v1"
ARMS = {
    "baseline",
    "treatment",
    "anchor",
    "within_document_rotation",
    "fit_mean_control",
}
PRIMARY_MAPPING = [
    1,
    1,
    2,
    2,
    7,
    7,
    8,
    8,
    9,
    9,
    9,
    22,
    22,
    22,
    22,
    23,
    23,
    23,
    23,
    26,
    26,
    27,
    27,
    27,
    30,
    30,
    30,
    30,
    30,
    35,
    35,
    35,
]
INPUT_ALIASES = {
    "cases": "cases-v1.json",
    "frozen_mappings": "FROZEN-MAPPINGS.json",
    "layer_audit_acceptance": "layer-audit-acceptance.json",
    "receiver_completion_acceptance": "receiver-completion-acceptance-v1.json",
    "sample_independent_acceptance": "sample-independent-acceptance-v1.json",
    "sample_manifest": "sample-manifest-v1.json",
    "sample_physical_completion": "sample-physical-completion-v1.json",
    "source_physical_completion": "source-physical-completion-v1.json",
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain an object")
    return value


def same_binding(value: Mapping[str, Any], path: Path, suffix: str) -> None:
    if (
        set(value) != {"path", "bytes", "sha256"}
        or not str(value["path"]).endswith(suffix)
        or value["bytes"] != path.stat().st_size
        or value["sha256"] != digest(path)
    ):
        raise ValueError(f"binding changed for {suffix}")


def flags(value: Mapping[str, Any]) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError("publication flags changed")


def module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def _alias(name: str) -> Path:
    candidates = (ROOT / "upload-v1" / name, ROOT / name)
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(name)


def protocol(path: Path, sha256: str) -> dict[str, Any]:
    value = load(path)
    if (
        digest(path) != sha256
        or value.get("schema") != "qwen-phi-token-alignment-probe-protocol/v1"
    ):
        raise ValueError("protocol identity changed")
    if (
        value.get("worker_id") != "gh200"
        or value.get("splits")
        != {"fit": 32, "selection": 32, "validation": 64, "samples_per_document": 8}
        or value.get("math")
        != {
            "ridge_fraction": 0.01,
            "bootstrap_seed": 2026100213,
            "bootstrap_samples": 10000,
            "mean_gain_minimum": 0.02,
            "positive_layers_minimum": 20,
        }
        or value.get("flags") != FLAGS
        or value.get("mapping")
        != {
            "name": "primary_monotone",
            "source_layers": PRIMARY_MAPPING,
            "anchor_source_layer": 0,
        }
    ):
        raise ValueError("protocol science contract changed")
    for name, expected in value["code"].items():
        same_binding(expected, _alias(name), "/" + name)
    if set(value["inputs"]) != set(INPUT_ALIASES):
        raise ValueError("protocol input aliases changed")
    for alias, filename in INPUT_ALIASES.items():
        same_binding(value["inputs"][alias], _alias(filename), "/" + filename)
    return value


def _score(value: Mapping[str, Any], documents: int, *, full: bool) -> None:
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
        set(value) != required
        or value["documents"] != documents
        or value["samples_per_document"] != 8
    ):
        raise ValueError("score schema changed")
    rows = value["document_r2"]
    if not isinstance(rows, list) or len(rows) != documents:
        raise ValueError("document score inventory changed")
    numeric = [
        value[key] for key in ("sse", "total", "pooled_r2", "article_macro_r2")
    ] + rows
    if any(
        isinstance(item, bool)
        or not isinstance(item, (int, float))
        or not math.isfinite(item)
        for item in numeric
    ):
        raise ValueError("score is nonfinite")
    if value["total"] <= 0 or not math.isclose(
        math.fsum(rows) / documents, value["article_macro_r2"], rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError("score arithmetic changed")
    pooled = 1.0 - float(value["sse"]) / float(value["total"])
    if not math.isclose(pooled, float(value["pooled_r2"]), rel_tol=0, abs_tol=1e-12):
        raise ValueError("pooled score arithmetic changed")
    if full and value["sse"] < 0:
        raise ValueError("score error is negative")


def _ridge(
    value: Mapping[str, Any],
    fit_samples: int,
    eval_samples: int,
    documents: int,
    blocks: int,
) -> None:
    if set(value) != {
        "fit_samples",
        "eval_samples",
        "target_width",
        "target_fit_mean_finite",
        "kernel",
        "fit",
        "eval",
        "features",
    }:
        raise ValueError("ridge result keys changed")
    if (
        value["fit_samples"] != fit_samples
        or value["eval_samples"] != eval_samples
        or value["target_width"] != 3072
        or value["target_fit_mean_finite"] is not True
    ):
        raise ValueError("ridge result geometry changed")
    features = value["features"]
    widths = [2048] * blocks
    if features != {
        "blocks": blocks,
        "block_widths": widths,
        "combined_width": 2048 * blocks,
        "projected_width": None,
        "scale_floor": 1e-6,
        "fit_only_normalization": True,
        "minimum_scales": features.get("minimum_scales"),
        "maximum_scales": features.get("maximum_scales"),
    }:
        raise ValueError("FIT-only feature contract changed")
    for scales in (features["minimum_scales"], features["maximum_scales"]):
        if (
            not isinstance(scales, list)
            or len(scales) != blocks
            or any(
                not isinstance(item, (int, float))
                or isinstance(item, bool)
                or not math.isfinite(item)
                for item in scales
            )
        ):
            raise ValueError("feature scale evidence changed")
    kernel = value["kernel"]
    if (
        kernel.get("samples") != fit_samples
        or kernel.get("ridge_fraction") != 0.01
        or not isinstance(kernel.get("eigenvalues"), list)
        or len(kernel["eigenvalues"]) != fit_samples
        or any(
            not isinstance(item, (int, float)) or not math.isfinite(item) or item < 0
            for item in kernel["eigenvalues"]
        )
    ):
        raise ValueError("kernel evidence changed")
    for section, count in (("fit", fit_samples // 8), ("eval", documents)):
        if set(value[section]) != {"k", "v"}:
            raise ValueError("K/V inventory changed")
        _score(value[section]["k"], count, full=True)
        _score(value[section]["v"], count, full=True)


def _layers(rows: Sequence[Mapping[str, Any]], split: str) -> None:
    documents = 32 if split == "selection" else 64
    fit_samples = 256 if split == "selection" else 512
    eval_samples = documents * 8
    if not isinstance(rows, list) or len(rows) != 32:
        raise ValueError(f"{split} layer inventory changed")
    for row in rows:
        if set(row) != ARMS:
            raise ValueError("arm inventory changed")
        for arm, blocks in (
            ("baseline", 2),
            ("treatment", 2),
            ("anchor", 1),
            ("within_document_rotation", 2),
        ):
            _ridge(row[arm], fit_samples, eval_samples, documents, blocks)
        control = row["fit_mean_control"]
        if set(control) != {"k", "v"}:
            raise ValueError("FIT-mean control changed")
        for channel in ("k", "v"):
            score = control[channel]
            if set(score) != {
                "document_r2",
                "article_macro_r2",
                "pooled_r2",
                "sse",
                "total",
            }:
                raise ValueError("FIT-mean score keys changed")
            if (
                score["document_r2"] != [0.0] * documents
                or score["article_macro_r2"] != 0.0
                or score["pooled_r2"] != 0.0
            ):
                raise ValueError("FIT-mean score changed")


def _replay(result: Mapping[str, Any], stats: Any, torch: Any) -> dict[str, Any]:
    selection_rows = result["selection_layers"]
    outer_rows = result["outer_layers"]
    _layers(selection_rows, "selection")
    _layers(outer_rows, "outer")
    selection = stats.summarize_split(
        [row["baseline"] for row in selection_rows],
        [row["treatment"] for row in selection_rows],
        torch,
        split="selection",
        expected_documents=32,
    )
    outer = stats.summarize_split(
        [row["baseline"] for row in outer_rows],
        [row["treatment"] for row in outer_rows],
        torch,
        split="outer",
        expected_documents=64,
    )
    classification = stats.classify_signal(selection, outer)
    if (
        result["selection"] != selection
        or result["outer"] != outer
        or result["classification"] != classification
    ):
        raise ValueError("producer classification does not replay")
    return classification


def _choices(
    result: Mapping[str, Any],
    run: Path,
    cases: Sequence[Mapping[str, Any]],
    features: Any,
    expected_mapping: Sequence[int],
) -> None:
    path = run / "alignment-choices.json"
    same_binding(result["alignment_choices"], path, "/alignment-choices.json")
    value = load(path)
    flags(value)
    if (
        value.get("schema") != "qwen-phi-token-alignment-choices/v1"
        or value.get("created_before_target_load") is not True
        or value.get("mapping") != list(expected_mapping)
        or not isinstance(value.get("cases"), list)
        or len(value["cases"]) != 128
    ):
        raise ValueError("target-blind choice receipt changed")
    observed = result["extraction_alignment_evidence"]
    if not isinstance(observed, list) or len(observed) != 128:
        raise ValueError("extraction alignment evidence changed")
    for case, declared, extracted in zip(cases, value["cases"], observed, strict=True):
        recomputed = features.shared_endpoint_indices(
            case["source_render"]["geometry"],
            case["target_render"]["geometry"],
            case["probe_positions"],
        )
        if (
            declared.get("case_id") != case["case_id"]
            or declared.get("audit_split") != case["audit_split"]
            or any(declared.get(key) != item for key, item in recomputed.items())
            or extracted.get("case_id") != case["case_id"]
            or any(extracted.get(key) != declared.get(key) for key in recomputed)
            or not isinstance(extracted.get("unchanged_rows"), list)
            or len(extracted["unchanged_rows"]) != 8
            or any(type(item) is not bool for item in extracted["unchanged_rows"])
            or extracted.get("changed_rows")
            != sum(not item for item in extracted.get("unchanged_rows", []))
            or not isinstance(extracted.get("overlap_single_source_indices"), list)
            or len(extracted["overlap_single_source_indices"]) != 8
        ):
            raise ValueError("alignment choice does not independently replay")


def _inputs(
    result: Mapping[str, Any],
    run: Path,
    cases: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
) -> None:
    path = run / "input-identities.json"
    same_binding(result["input_identities"], path, "/input-identities.json")
    value = load(path)
    flags(value)
    if value.get("unchanged") is not True or value.get("before") != value.get("after"):
        raise ValueError("input identity changed")
    rows = {row["case_id"]: row for row in manifest["rows"]}
    before = value["before"]
    if len(before) != 128 or [row["case_id"] for row in before] != [
        case["case_id"] for case in cases
    ]:
        raise ValueError("input case order changed")
    for case, identity in zip(cases, before, strict=True):
        expected_sample = rows[case["case_id"]]["sample"]
        for actual, expected in (
            (identity["source"], case["capture"]["file"]),
            (identity["sample"], expected_sample),
        ):
            if (
                actual["path"] != expected["path"]
                or actual["bytes"] != expected["bytes"]
                or actual["sha256"] != expected["sha256"]
            ):
                raise ValueError("bound historical input identity changed")


def _lifecycle(
    run: Path, result_path: Path, protocol_sha256: str, expected_remote_run: Path
) -> None:
    parent = run.parent
    for marker in (run / "FAILED.json", parent / "dispatch-failed.json"):
        if marker.exists():
            raise ValueError("failure marker exists")
    run_receipt, work, cleanup = (
        load(run / "RUN.json"),
        load(run / "WORK-COMPLETE.json"),
        load(run / "cleanup.json"),
    )
    dispatch, monitor, launch, exit_receipt = (
        load(parent / "dispatch.json"),
        load(parent / "monitor-launch.json"),
        load(parent / "launch.json"),
        load(parent / "exit.json"),
    )
    for value in (run_receipt, work, dispatch, monitor, launch, exit_receipt):
        flags(value)
    if (
        set(run_receipt) != {"schema", "protocol_sha256", "pid", *FLAGS}
        or set(work)
        != {
            "schema",
            "protocol_sha256",
            "result",
            "cleanup",
            "exit_status",
            *FLAGS,
        }
        or set(dispatch)
        != {"unix", "protocol_sha256", "cublas_workspace_config", *FLAGS}
        or set(monitor)
        != {"monitor_pid", "unix", "output", "cublas_workspace_config", *FLAGS}
        or set(launch)
        != {"pid", "monitor_pid", "started_unix", "cublas_workspace_config", *FLAGS}
        or set(exit_receipt)
        != {
            "unix",
            "returncode",
            "timed_out",
            "pid",
            "signals_received",
            "error",
            "cublas_workspace_config",
            *FLAGS,
        }
    ):
        raise ValueError("terminal receipt keys changed")
    pid = run_receipt.get("pid")
    timestamps = (
        dispatch["unix"],
        monitor["unix"],
        launch["started_unix"],
        exit_receipt["unix"],
    )
    if (
        run_receipt.get("schema") != RESULT_SCHEMA
        or run_receipt.get("protocol_sha256") != protocol_sha256
        or type(pid) is not int
        or pid <= 0
        or launch.get("pid") != pid
        or exit_receipt.get("pid") != pid
        or exit_receipt.get("returncode") != 0
        or exit_receipt.get("timed_out") is not False
        or exit_receipt.get("signals_received") != []
        or exit_receipt.get("error") is not None
        or launch.get("monitor_pid") != monitor.get("monitor_pid")
        or dispatch.get("protocol_sha256") != protocol_sha256
        or monitor.get("output") != str(expected_remote_run)
        or any(
            value.get("cublas_workspace_config") != ":4096:8"
            for value in (dispatch, monitor, launch, exit_receipt)
        )
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
            for value in timestamps
        )
        or dispatch["unix"] > monitor["unix"]
        or exit_receipt["unix"] < launch["started_unix"]
        or work.get("schema") != RESULT_SCHEMA
        or work.get("protocol_sha256") != protocol_sha256
        or work.get("exit_status") != 0
        or cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    ):
        raise ValueError("successful lifecycle closure changed")
    same_binding(work["result"], result_path, "/result.json")
    same_binding(work["cleanup"], run / "cleanup.json", "/cleanup.json")
    progress = [
        json.loads(line) for line in (run / "progress.jsonl").read_text().splitlines()
    ]
    if progress != [
        {"stage": "extraction", "completed": index, "total": 128}
        for index in range(1, 129)
    ]:
        raise ValueError("progress journal changed")


def _resources(
    result: Mapping[str, Any], protocol_value: Mapping[str, Any], run_pid: int
) -> None:
    rows = result["resource_observations"]
    expected = [
        "configured",
        *[f"extraction-{i}" for i in range(1, 129)],
        *[f"layer-{i}" for i in range(32)],
    ]
    if not isinstance(rows, list) or [row.get("stage") for row in rows] != expected:
        raise ValueError("resource observation order changed")
    cuda = protocol_value["cuda"]
    for row in rows:
        if set(row) != {
            "stage",
            "owners",
            "protected_pid_present",
            "foreign_owner_present",
            "process_bytes",
            "host_rss_bytes",
            "allocated_bytes",
            "reserved_bytes",
            "peak_reserved_bytes",
        }:
            raise ValueError("resource observation keys changed")
        numeric = (
            "process_bytes",
            "host_rss_bytes",
            "allocated_bytes",
            "reserved_bytes",
            "peak_reserved_bytes",
        )
        if any(type(row.get(key)) is not int or row[key] < 0 for key in numeric):
            raise ValueError("resource observation changed")
        if (
            row["process_bytes"] > cuda["process_ceiling_bytes"]
            or row["host_rss_bytes"] > cuda["host_rss_ceiling_bytes"]
            or row["peak_reserved_bytes"] > cuda["allocator_limit_bytes"]
            or row.get("protected_pid_present") is not True
            or row.get("foreign_owner_present") is not False
        ):
            raise ValueError("resource ceiling evidence failed")
        owners = row["owners"]
        if (
            not isinstance(owners, list)
            or any(set(owner) != {"gpu_uuid", "pid", "memory_mib"} for owner in owners)
            or {owner["pid"] for owner in owners} != {cuda["protected_pid"], run_pid}
            or any(owner["gpu_uuid"] != cuda["gpu_uuid"] for owner in owners)
        ):
            raise ValueError("resource owner evidence changed")


def _admission(
    result: Mapping[str, Any], run: Path, protocol_value: Mapping[str, Any]
) -> None:
    path = run / "admission.json"
    same_binding(result["admission"], path, "/admission.json")
    value = load(path)
    flags(value)
    if set(value) != {"owners", "free_bytes", "host_available_bytes", *FLAGS}:
        raise ValueError("admission keys changed")
    owners = value["owners"]
    cuda = protocol_value["cuda"]
    if (
        not isinstance(owners, list)
        or len(owners) != 1
        or set(owners[0]) != {"gpu_uuid", "pid", "memory_mib"}
        or owners[0]["gpu_uuid"] != cuda["gpu_uuid"]
        or owners[0]["pid"] != cuda["protected_pid"]
        or type(owners[0]["memory_mib"]) is not int
        or owners[0]["memory_mib"] < 0
        or type(value["free_bytes"]) is not int
        or value["free_bytes"] < cuda["minimum_free_bytes"]
        or type(value["host_available_bytes"]) is not int
        or value["host_available_bytes"] < cuda["host_rss_ceiling_bytes"]
    ):
        raise ValueError("admission evidence changed")


def evaluate(run: Path, protocol_path: Path, protocol_sha256: str) -> dict[str, Any]:
    protocol_value = protocol(protocol_path, protocol_sha256)
    result_path = run / "result.json"
    result = load(result_path)
    flags(result)
    if (
        set(result)
        != {
            "schema",
            "protocol_sha256",
            "cases",
            "selection_layers",
            "outer_layers",
            "selection",
            "outer",
            "classification",
            "alignment_choices",
            "extraction_alignment_evidence",
            "input_identities",
            "admission",
            "resource_observations",
            "model_loaded",
            "training_performed",
            *FLAGS,
        }
        or result.get("schema") != RESULT_SCHEMA
        or result.get("protocol_sha256") != protocol_sha256
        or result.get("cases") != 128
        or result.get("model_loaded") is not False
        or result.get("training_performed") is not False
    ):
        raise ValueError("result scope changed")
    torch = __import__("torch")
    stats = module(_alias("alignment_stats.py"), "alignment_outcome_stats")
    features = module(_alias("alignment_features.py"), "alignment_outcome_features")
    replay = _replay(result, stats, torch)
    cases_payload = load(_alias("cases-v1.json"))
    cases = cases_payload["edges"]["qwen3_to_phi3"]["cases"]
    manifest = load(_alias("sample-manifest-v1.json"))
    _choices(result, run, cases, features, protocol_value["mapping"]["source_layers"])
    _inputs(result, run, cases, manifest)
    _admission(result, run, protocol_value)
    run_pid = load(run / "RUN.json").get("pid")
    if type(run_pid) is not int:
        raise ValueError("RUN pid changed")
    _resources(result, protocol_value, run_pid)
    _lifecycle(
        run,
        result_path,
        protocol_sha256,
        Path(protocol_value["output_root"]) / "run-v1",
    )
    return {
        "schema": COMPARISON_SCHEMA,
        "protocol": binding(protocol_path),
        "result": binding(result_path),
        "run": str(run),
        "independent_replay": replay,
        "historical_tensor_content_rehashed": False,
        "metadata_only_postprocessing": True,
        **FLAGS,
    }


def write(path: Path, value: Mapping[str, Any]) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, evaluate(args.run, args.protocol, args.protocol_sha256))


if __name__ == "__main__":
    main()
