"""Fixed two-source linear-kernel probe over accepted cached TRAIN features."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import traceback
from typing import Any, Mapping


SCHEMA = "qwen-phi-multisource-probe-protocol/v1"
RESULT_SCHEMA = "qwen-phi-multisource-probe-result/v1"
PRIMARY = (1, 1, 2, 2, 7, 7, 8, 8, 9, 9, 9, 22, 22, 22, 22, 23,
           23, 23, 23, 26, 26, 27, 27, 27, 30, 30, 30, 30, 30, 35, 35, 35)
DEPTH = (0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17,
         18, 19, 20, 21, 23, 24, 25, 26, 27, 28, 29, 30, 32, 33, 34, 35)
TREATED = tuple(i for i, (primary, depth) in enumerate(zip(PRIMARY, DEPTH, strict=True))
                if depth not in {primary, 0})
UNTREATED = tuple(i for i in range(32) if i not in TREATED)
FLAGS = {"quality_certified": False, "qualification_allowed": False,
         "route_qualified": False, "promotion_allowed": False,
         "winner_selected": False}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def check(binding: Mapping[str, Any], *, content: bool = True) -> Path:
    if set(binding) != {"path", "bytes", "sha256"}:
        raise ValueError("binding fields changed")
    path = Path(str(binding["path"]))
    if path.is_symlink() or not path.is_file() or path.stat().st_size != binding["bytes"]:
        raise ValueError(f"bound file changed: {path}")
    if content and sha(path) != binding["sha256"]:
        raise ValueError(f"bound content changed: {path}")
    return path


def _false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(f"{label} publication flags changed")


def validate_protocol(protocol: Mapping[str, Any], protocol_sha256: str) -> dict[str, Any]:
    if protocol.get("schema") != SCHEMA or protocol.get("protocol_sha256") != protocol_sha256:
        raise ValueError("protocol identity changed")
    _false_flags(protocol, "protocol")
    code = protocol.get("code")
    expected_code = {"multi_source_probe.py", "compare_probe.py", "queue_job.py", "PLAN.md",
                     "sample-manifest-v1.json", "audit-acceptance-v1.json",
                     "workspace-cache-diagnostic-v1.json"}
    if not isinstance(code, dict) or set(code) != expected_code:
        raise ValueError("bound code inventory changed")
    for name in sorted(expected_code):
        check(code[name])
    if protocol.get("postprocessor") != code["compare_probe.py"]:
        raise ValueError("postprocessor binding changed")
    cleanup_failure = json.loads(check(protocol["cleanup_failure"]).read_text())
    failed_execution = json.loads(check(protocol["failed_execution"]).read_text())
    diagnostic = json.loads(check(code["workspace-cache-diagnostic-v1.json"]).read_text())
    if cleanup_failure != {
        "allocated_bytes": 33_554_432,
        "reserved_bytes": 150_994_944,
        "strict_zero": False,
    } or failed_execution.get("error") != "probe CUDA cleanup was not strict-zero":
        raise ValueError("frozen cleanup failure evidence changed")
    if (
        diagnostic.get("standard_barrier_without_workspace_clear")
        != {"allocated_bytes": 33_554_432, "reserved_bytes": 33_554_432}
        or diagnostic.get("after_workspace_clear")
        != {"allocated_bytes": 0, "reserved_bytes": 0}
        or diagnostic.get("models_loaded") is not False
        or diagnostic.get("source_tensors_read") is not False
        or diagnostic.get("gpu_uuid") != protocol.get("gpu_uuid")
        or diagnostic.get("protected_pid") != protocol.get("protected_pid")
    ):
        raise ValueError("workspace-cache diagnostic changed")
    if (
        protocol.get("worker_id") != "gh200"
        or protocol.get("gpu_uuid") != "GPU-6921986c-762e-7cca-b03f-abc354e13109"
        or protocol.get("protected_pid") != 25085
        or protocol.get("minimum_free_bytes") != 50 * 1024**3
        or protocol.get("allocator_limit_bytes") != 44 * 1024**3
        or protocol.get("process_ceiling_bytes") != 48 * 1024**3
        or protocol.get("timeout_seconds") != 1800
        or protocol.get("ridge_fraction") != 0.01
        or protocol.get("bootstrap_samples") != 10_000
        or protocol.get("bootstrap_seed") != 2026100203
        or protocol.get("treated_targets") != list(TREATED)
        or protocol.get("untreated_targets") != list(UNTREATED)
        or protocol.get("primary_map") != list(PRIMARY)
        or protocol.get("depth_map") != list(DEPTH)
        or protocol.get("support_gates") != {
            "mean_k_delta": 0.02, "mean_v_delta": 0.02,
            "joint_layers": 16, "bootstrap_lower_strictly_positive": True,
            "null_k_delta": 0.02, "null_v_delta": 0.02,
            "untreated_tolerance": 1e-10,
        }
        or protocol.get("lock") != {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769, "inode": 19190451,
        }
    ):
        raise ValueError("frozen probe contract changed")
    manifest = json.loads(check(protocol["samples"]).read_text())
    if manifest.get("schema") != "qwen-phi-multisource-samples/v1":
        raise ValueError("sample manifest schema changed")
    _false_flags(manifest, "sample manifest")
    rows = manifest.get("rows")
    if not isinstance(rows, list) or len(rows) != 128:
        raise ValueError("sample manifest count changed")
    counts = {split: sum(row.get("split") == split for row in rows)
              for split in ("fit", "selection", "validation")}
    if counts != {"fit": 32, "selection": 32, "validation": 64}:
        raise ValueError("sample split changed")
    for row in rows:
        if (set(row) != {"case_id", "split", "positions", "probe_positions", "sample"}
                or len(row["probe_positions"]) != 8
                or len(set(row["probe_positions"])) != 8
                or not set(row["probe_positions"]) <= set(row["positions"])):
            raise ValueError("sample row changed")
    acceptance = json.loads(check(protocol["audit_acceptance"]).read_text())
    if (acceptance.get("schema")
            != "layer-audit-gh200-admission-retry-independent-acceptance/v1"
            or acceptance.get("verdict") != "PASS_EXECUTION_VALID_DIAGNOSTIC_RESULT"
            or acceptance.get("bindings", {}).get("result", {}).get("sha256")
            != protocol["audit_result"]["sha256"]
            or acceptance.get("bindings", {}).get("frozen_mappings", {}).get("sha256")
            != protocol["frozen_mappings"]["sha256"]):
        raise ValueError("accepted audit evidence changed")
    _false_flags(acceptance, "audit acceptance")
    audit_result = json.loads(check(protocol["audit_result"]).read_text())
    mappings = json.loads(check(protocol["frozen_mappings"]).read_text())
    if (audit_result.get("primary") != "primary_monotone"
            or mappings.get("mappings", {}).get("primary_monotone", {}).get(
                "source_by_target") != list(PRIMARY)):
        raise ValueError("accepted primary mapping changed")
    return manifest


def _gpu_rows() -> list[dict[str, Any]]:
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
         "--format=csv,noheader,nounits"], capture_output=True, text=True,
        timeout=15, check=True,
    )
    rows = []
    for line in result.stdout.splitlines():
        if line.strip():
            gpu, pid, memory = [part.strip() for part in line.split(",", 2)]
            rows.append({"gpu_uuid": gpu, "pid": int(pid),
                         "used_gpu_memory_mib": int(memory)})
    return rows


def admission(protocol: Mapping[str, Any]) -> dict[str, Any]:
    rows = [row for row in _gpu_rows() if row["gpu_uuid"] == protocol["gpu_uuid"]]
    if [row["pid"] for row in rows] != [protocol["protected_pid"]]:
        raise RuntimeError("selected GPU owners changed")
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15, check=True,
    )
    free = {line.split(",")[0].strip(): int(line.split(",")[1]) * 1024**2
            for line in query.stdout.splitlines() if line.strip()}[protocol["gpu_uuid"]]
    if free < protocol["minimum_free_bytes"]:
        raise RuntimeError("selected GPU free-memory admission failed")
    return {"owners": rows, "free_bytes": free}


def resource_observation(protocol: Mapping[str, Any], torch: Any, stage: str) -> dict[str, Any]:
    own = [row for row in _gpu_rows()
           if row["gpu_uuid"] == protocol["gpu_uuid"] and row["pid"] == os.getpid()]
    if len(own) != 1:
        raise RuntimeError("probe process GPU ownership is missing or duplicated")
    process_bytes = own[0]["used_gpu_memory_mib"] * 1024**2
    allocated = int(torch.cuda.memory_allocated())
    reserved = int(torch.cuda.memory_reserved())
    peak = int(torch.cuda.max_memory_reserved())
    if process_bytes > protocol["process_ceiling_bytes"] or peak > protocol["allocator_limit_bytes"]:
        raise RuntimeError("probe resource ceiling exceeded")
    return {"stage": stage, "process_bytes": process_bytes,
            "allocated_bytes": allocated, "reserved_bytes": reserved,
            "peak_reserved_bytes": peak}


def acquire(protocol: Mapping[str, Any]) -> Any:
    lock = Path(protocol["lock"]["path"]).open("r+")
    identity = os.fstat(lock.fileno())
    if (identity.st_dev, identity.st_ino) != (64769, 19190451):
        lock.close()
        raise ValueError("persistent lock identity changed")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    return lock


def release_cuda(torch: Any) -> None:
    """Release deferred tensors and the cuBLAS workspace before measuring zero."""
    gc.collect()
    torch.cuda.synchronize()
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def _rotation(samples: int, per_document: int, torch: Any, device: Any) -> Any:
    if samples % per_document:
        raise ValueError("documents are not complete")
    base = torch.arange(samples, device=device).reshape(-1, per_document)
    return base.roll(-1, dims=1).reshape(-1)


def _document_components(
    prediction: Any, observed: Any, per_document: int, torch: Any
) -> tuple[Any, Any, Any]:
    shape = (-1, per_document, prediction.shape[-1])
    error = (prediction - observed).reshape(shape).square().sum(dim=(1, 2))
    total = observed.reshape(shape).square().sum(dim=(1, 2))
    if not bool((total > 0).all()):
        raise ValueError("target document variance is zero")
    return 1.0 - error / total, error, total


def fit_evaluate(
    source_fit: Any,
    target_fit: Any,
    source_eval: Any,
    target_eval: Any,
    torch: Any,
    *,
    per_document: int = 8,
) -> dict[str, Any]:
    """Evaluate baseline, fixed companion, and shuffled-companion KRR."""
    if (source_fit.shape[0] != 36 or target_fit.shape[0] != 32
            or source_eval.shape[0] != 36 or target_eval.shape[0] != 32
            or source_fit.shape[2] != 2048 or source_eval.shape[2] != 2048
            or source_fit.shape[1] != target_fit.shape[1]
            or source_eval.shape[1] != target_eval.shape[1]
            or target_fit.shape[2] != 6144 or target_eval.shape[2] != 6144):
        raise ValueError("probe tensor geometry changed")
    sf64 = source_fit.double()
    se64 = source_eval.double()
    mean = sf64.mean(1, keepdim=True)
    scale = (sf64 - mean).square().mean(1, keepdim=True).sqrt().clamp_min(1e-6)
    # Match the accepted audit exactly: the FIT Gram sees FP32-quantized
    # standardized features, while the held-out cross-kernel recomputes the
    # FIT and EVAL standardized values in FP64 from the original FP32 tensors.
    sf_kernel = ((sf64 - mean) / scale).to(dtype=source_fit.dtype).double()
    sf_cross = (sf64 - mean) / scale
    se_cross = (se64 - mean) / scale
    kernels = torch.einsum("snd,smd->snm", sf_kernel, sf_kernel)
    crosses = torch.einsum("snd,smd->snm", se_cross, sf_cross)
    fit_perm = _rotation(sf64.shape[1], per_document, torch, sf64.device)
    eval_perm = _rotation(se64.shape[1], per_document, torch, se64.device)
    identity = torch.eye(sf64.shape[1], dtype=torch.float64, device=sf64.device)
    half = target_fit.shape[2] // 2
    result = {name: {"k": [], "v": [], "document_k": [], "document_v": [],
                     "document_k_error": [], "document_k_total": [],
                     "document_v_error": [], "document_v_total": [], "lambdas": []}
              for name in ("baseline", "treatment", "shuffled")}
    for target_layer in range(32):
        target_mean = target_fit[target_layer].double().mean(0, keepdim=True)
        yfit = target_fit[target_layer].double() - target_mean
        yeval = target_eval[target_layer].double() - target_mean
        primary = PRIMARY[target_layer]
        depth = DEPTH[target_layer]
        base_layers = tuple(dict.fromkeys((primary, 0)))
        treatment_layers = tuple(dict.fromkeys((primary, depth, 0)))
        matrices: dict[str, tuple[Any, Any]] = {
            "baseline": (
                sum((kernels[i] for i in base_layers), start=torch.zeros_like(kernels[0])),
                sum((crosses[i] for i in base_layers), start=torch.zeros_like(crosses[0])),
            ),
            "treatment": (
                sum((kernels[i] for i in treatment_layers), start=torch.zeros_like(kernels[0])),
                sum((crosses[i] for i in treatment_layers), start=torch.zeros_like(crosses[0])),
            ),
        }
        if target_layer in TREATED:
            other = tuple(i for i in treatment_layers if i != depth)
            matrices["shuffled"] = (
                sum((kernels[i] for i in other), start=torch.zeros_like(kernels[0]))
                + kernels[depth][fit_perm][:, fit_perm],
                sum((crosses[i] for i in other), start=torch.zeros_like(crosses[0]))
                + crosses[depth][eval_perm][:, fit_perm],
            )
        else:
            matrices["shuffled"] = matrices["baseline"]
        for name, (kernel, cross) in matrices.items():
            ridge = 0.01 * kernel.diagonal().mean()
            if not bool(torch.isfinite(ridge)) or float(ridge.item()) <= 0:
                raise ValueError("ridge scale is zero or nonfinite")
            coefficient = torch.linalg.solve(kernel + ridge * identity, yfit)
            prediction = cross @ coefficient
            result[name]["lambdas"].append(float(ridge.item()))
            for channel, slc in (("k", slice(None, half)), ("v", slice(half, None))):
                docs, errors, totals = _document_components(
                    prediction[:, slc], yeval[:, slc], per_document, torch
                )
                result[name][channel].append(float(docs.mean().item()))
                result[name]["document_" + channel].append(docs.cpu().tolist())
                result[name]["document_" + channel + "_error"].append(
                    errors.cpu().tolist()
                )
                result[name]["document_" + channel + "_total"].append(
                    totals.cpu().tolist()
                )
    return result


def _bootstrap(values: list[float], samples: int, seed: int, torch: Any) -> dict[str, float]:
    tensor = torch.tensor(values, dtype=torch.float64)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    indices = torch.randint(0, len(values), (samples, len(values)), generator=generator)
    means = tensor[indices].mean(1).sort().values
    return {"mean": float(tensor.mean()), "lower": float(means[int(samples * 0.025)]),
            "upper": float(means[min(samples - 1, int(samples * 0.975))])}


def summarize(scores: Mapping[str, Any], protocol: Mapping[str, Any], torch: Any) -> dict[str, Any]:
    baseline, treatment, shuffled = (scores[name] for name in
                                      ("baseline", "treatment", "shuffled"))
    treated = list(TREATED)
    delta_k = [treatment["k"][i] - baseline["k"][i] for i in treated]
    delta_v = [treatment["v"][i] - baseline["v"][i] for i in treated]
    null_k = [treatment["k"][i] - shuffled["k"][i] for i in treated]
    null_v = [treatment["v"][i] - shuffled["v"][i] for i in treated]
    joint = sum(dk > 0 and dv > 0 for dk, dv in zip(delta_k, delta_v, strict=True))
    documents = len(treatment["document_k"][0])
    paired = []
    for document in range(documents):
        values = []
        for layer in treated:
            values.append(((treatment["document_k"][layer][document]
                            - baseline["document_k"][layer][document])
                           + (treatment["document_v"][layer][document]
                              - baseline["document_v"][layer][document])) / 2)
        paired.append(sum(values) / len(values))
    bootstrap = _bootstrap(paired, protocol["bootstrap_samples"],
                           protocol["bootstrap_seed"], torch)
    untreated_errors = []
    for layer in UNTREATED:
        for channel in ("k", "v"):
            untreated_errors.append(
                abs(treatment[channel][layer] - baseline[channel][layer])
            )
            untreated_errors.extend(
                abs(a - b)
                for a, b in zip(
                    treatment["document_" + channel][layer],
                    baseline["document_" + channel][layer],
                    strict=True,
                )
            )
    untreated_error = max(untreated_errors)
    gates = protocol["support_gates"]
    evidence = {
        "mean_k_delta": sum(delta_k) / len(delta_k),
        "mean_v_delta": sum(delta_v) / len(delta_v),
        "joint_improved_targets": joint,
        "mean_k_delta_over_shuffled": sum(null_k) / len(null_k),
        "mean_v_delta_over_shuffled": sum(null_v) / len(null_v),
        "paired_document_bootstrap": bootstrap,
        "untreated_max_absolute_error": untreated_error,
    }
    evidence["supported"] = (
        evidence["mean_k_delta"] >= gates["mean_k_delta"]
        and evidence["mean_v_delta"] >= gates["mean_v_delta"]
        and joint >= gates["joint_layers"]
        and bootstrap["lower"] > 0
        and evidence["mean_k_delta_over_shuffled"] >= gates["null_k_delta"]
        and evidence["mean_v_delta_over_shuffled"] >= gates["null_v_delta"]
        and untreated_error <= gates["untreated_tolerance"]
    )
    return evidence


def replay_baseline(
    scores: Mapping[str, Any],
    accepted: Mapping[str, Any],
    *,
    tolerance: float = 1e-10,
) -> dict[str, Any]:
    baseline = scores["baseline"]
    maximum = 0.0
    for target, source in enumerate(PRIMARY):
        maximum = max(maximum, abs(baseline["lambdas"][target]
                                   - accepted["lambdas"][source]))
        for channel in ("k", "v"):
            maximum = max(maximum, abs(baseline[channel][target]
                                       - accepted[channel + "_r2"][source][target]))
            observed = baseline["document_" + channel][target]
            expected = [row[source][target]
                        for row in accepted["document_" + channel + "_r2"]]
            maximum = max(maximum, *(abs(a - b) for a, b in zip(observed, expected, strict=True)))
    if maximum > tolerance:
        raise ValueError("single-layer audit baseline replay changed")
    return {"all_32_targets": True, "tolerance": tolerance,
            "maximum_absolute_error": maximum}


def evidence(
    split: str,
    fit_splits: list[str],
    case_ids: list[str],
    scores: Mapping[str, Any],
) -> dict[str, Any]:
    rows = []
    for document, case_id in enumerate(case_ids):
        layers = []
        for layer in range(32):
            layer_row: dict[str, Any] = {"target_layer": layer}
            for mode in ("baseline", "treatment", "shuffled"):
                layer_row[mode] = {
                    channel + "_" + suffix: scores[mode][
                        "document_" + channel + "_" + suffix
                    ][layer][document]
                    for channel in ("k", "v")
                    for suffix in ("error", "total")
                }
            layers.append(layer_row)
        rows.append({"case_id": case_id, "layers": layers})
    return {
        "schema": "qwen-phi-multisource-probe-evidence/v1",
        "split": split,
        "fit_splits": fit_splits,
        "case_ids": case_ids,
        "lambdas": {mode: scores[mode]["lambdas"]
                    for mode in ("baseline", "treatment", "shuffled")},
        "rows": rows,
        **FLAGS,
    }


def _load_split(rows: list[dict[str, Any]], splits: set[str], torch: Any) -> tuple[Any, Any]:
    source, target = [], []
    for row in rows:
        if row["split"] not in splits:
            continue
        path = check(row["sample"])
        value = torch.load(path, map_location="cpu", weights_only=True)
        if (value.get("positions") != row["positions"]
                or list(value["source"].shape)[0::2] != [36, 2048]
                or list(value["target"].shape)[0::2] != [32, 6144]):
            raise ValueError("cached sample positions changed")
        indices = [row["positions"].index(position) for position in row["probe_positions"]]
        source.append(value["source"][:, indices])
        target.append(value["target"][:, indices])
    return torch.cat(source, 1).to("cuda:0"), torch.cat(target, 1).to("cuda:0")


def _numerics(
    protocol: dict[str, Any], manifest: dict[str, Any], torch: Any, output: Path
) -> dict[str, Any]:
    rows = manifest["rows"]
    frozen = json.loads(check(protocol["frozen_mappings"]).read_text())
    accepted_result = json.loads(check(protocol["audit_result"]).read_text())
    xf, yf = _load_split(rows, {"fit"}, torch)
    xs, ys = _load_split(rows, {"selection"}, torch)
    selection = fit_evaluate(xf, yf, xs, ys, torch)
    selection_replay = replay_baseline(selection, frozen["inner_probe"])
    del xf, yf, xs, ys
    release_cuda(torch)
    selection_resources = resource_observation(protocol, torch, "selection")
    xr, yr = _load_split(rows, {"fit", "selection"}, torch)
    xv, yv = _load_split(rows, {"validation"}, torch)
    validation = fit_evaluate(xr, yr, xv, yv, torch)
    validation_replay = replay_baseline(validation, accepted_result["outer_probe"])
    del xr, yr, xv, yv
    release_cuda(torch)
    validation_resources = resource_observation(protocol, torch, "validation")
    selection_summary = summarize(selection, protocol, torch)
    validation_summary = summarize(validation, protocol, torch)
    supported = selection_summary["supported"] and validation_summary["supported"]
    split_ids = {split: [row["case_id"] for row in rows if row["split"] == split]
                 for split in ("fit", "selection", "validation")}
    selection_path = output / "selection-evidence.json"
    validation_path = output / "validation-evidence.json"
    write(selection_path, evidence("selection", ["fit"], split_ids["selection"], selection))
    write(validation_path, evidence(
        "validation", ["fit", "selection"], split_ids["validation"], validation
    ))
    return {
        "schema": RESULT_SCHEMA,
        "classification": ("MULTISOURCE_PROBE_SUPPORTED" if supported
                           else "MULTISOURCE_PROBE_NOT_SUPPORTED"),
        "treated_targets": list(TREATED), "untreated_targets": list(UNTREATED),
        "fit_case_ids": split_ids["fit"],
        "selection": {"case_ids": split_ids["selection"],
                      "summary": selection_summary, "baseline_replay": selection_replay,
                      "evidence": {"path": str(selection_path),
                                   "bytes": selection_path.stat().st_size,
                                   "sha256": sha(selection_path)}},
        "validation": {"case_ids": split_ids["validation"],
                       "summary": validation_summary, "baseline_replay": validation_replay,
                       "evidence": {"path": str(validation_path),
                                    "bytes": validation_path.stat().st_size,
                                    "sha256": sha(validation_path)}},
        "fit_provenance": {"fit_documents": 32, "refit_documents": 64,
                           "samples_per_document": 8, "ridge_fraction": 0.01,
                           "source_feature": "aligned_combined_k_then_v",
                           "source_width": 2048, "target_width": 6144},
        "resource_observations": [selection_resources, validation_resources],
        "probe_internal_only": True, "historically_exposed_train": True,
        **FLAGS,
    }


def execute(protocol: dict[str, Any], manifest: dict[str, Any], output: Path) -> dict[str, Any]:
    lock = acquire(protocol)
    torch = None
    primary = None
    primary_evidence_error = None
    result = None
    try:
        observed = admission(protocol)
        write(output / "admission.json", {**observed, **FLAGS})
        import torch as torch_module
        torch = torch_module
        torch.set_num_threads(8)
        torch.manual_seed(2026100203)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(protocol["allocator_limit_bytes"] / total)
        result = _numerics(protocol, manifest, torch, output)
    except BaseException as error:
        formatted = traceback.format_exc()
        primary = error.with_traceback(None)
        try:
            write(output / "primary-error.json", {
                "error_type": type(error).__name__, "error": str(error),
                "traceback": formatted, **FLAGS,
            })
        except BaseException as evidence_error:
            primary_evidence_error = evidence_error.with_traceback(None)
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)
    cleanup_error = None
    try:
        if torch is not None:
            release_cuda(torch)
            cleanup = {"allocated_bytes": int(torch.cuda.memory_allocated()),
                       "reserved_bytes": int(torch.cuda.memory_reserved())}
            cleanup["strict_zero"] = not cleanup["allocated_bytes"] and not cleanup["reserved_bytes"]
            write(output / "cleanup.json", cleanup)
            if not cleanup["strict_zero"]:
                raise RuntimeError("probe CUDA cleanup was not strict-zero")
    except BaseException as error:
        cleanup_error = error.with_traceback(None)
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
    if primary is not None:
        secondary = cleanup_error or primary_evidence_error
        if secondary is not None:
            raise primary from secondary
        raise primary
    if cleanup_error is not None:
        raise cleanup_error
    if result is None:
        raise RuntimeError("probe numerical scope returned no result")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if sha(args.protocol) != args.protocol_sha256:
        raise ValueError("protocol hash changed")
    protocol = json.loads(args.protocol.read_text())
    protocol["protocol_sha256"] = args.protocol_sha256
    manifest = validate_protocol(protocol, args.protocol_sha256)
    if args.validate_only:
        print(json.dumps({"protocol_sha256": args.protocol_sha256,
                          "cpu_validation_passed": True, "gpu_started": False, **FLAGS}))
        return 0
    output = Path(protocol["output_root"]) / "run-v1"
    output.mkdir(parents=True, exist_ok=False)
    write(output / "RUN.json", {"pid": os.getpid(), "unix": time.time(),
                                "protocol_sha256": args.protocol_sha256, **FLAGS})
    previous = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, lambda _signal, _frame: (_ for _ in ()).throw(
        TimeoutError("multisource probe exceeded runtime bound")))
    signal.alarm(protocol["timeout_seconds"])
    try:
        result = execute(protocol, manifest, output)
        write(output / "result.json", {**result, "protocol_sha256": args.protocol_sha256})
        write(output / "WORK-COMPLETE.json", {"pid": os.getpid(), "unix": time.time(),
                                     "result_sha256": sha(output / "result.json"),
                                     "protocol_sha256": args.protocol_sha256, **FLAGS})
        return 0
    except BaseException as error:
        formatted = traceback.format_exc()
        write(output / "FAILED.json", {"error_type": type(error).__name__,
                                       "error": str(error), "traceback": formatted, **FLAGS})
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
