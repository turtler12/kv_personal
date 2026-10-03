"""Bounded, read-only-on-models CUDA audit of source/recipient layer correspondence."""
from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import traceback
from typing import Any

FLAGS = {name: False for name in (
    "quality_certified", "qualification_allowed", "route_qualified",
    "promotion_allowed", "winner_selected",
)}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def check(record: dict[str, Any]) -> Path:
    path = Path(record["path"])
    if not path.is_file() or path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
        raise ValueError(f"bound file mismatch: {path}")
    return path


def write(path: Path, data: Any) -> None:
    with path.open("x") as stream:
        json.dump(jsonable(data), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def event(output: Path, stage: str, **fields: Any) -> None:
    row = {"unix": time.time(), "stage": stage, **fields}
    with (output / "progress.jsonl").open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(row), flush=True)


def jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return jsonable(asdict(value))
    if hasattr(value, "detach"):
        return getattr(value, "detach")().cpu().tolist()
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def validate_splits(cases: list[dict[str, Any]]) -> None:
    if len(cases) != 128 or len({c["case_id"] for c in cases}) != 128:
        raise ValueError("expected 128 unique audit cases")
    if len({c["article_sha256"] for c in cases}) != 128:
        raise ValueError("article leakage across audit splits")
    if {s: sum(c["audit_split"] == s for c in cases)
            for s in ("fit", "selection", "validation")} != {
                "fit": 32, "selection": 32, "validation": 64}:
        raise ValueError("nested audit split changed")
    for c in cases:
        if len(c["cka_positions"]) != 128 or len(set(c["cka_positions"])) != 128:
            raise ValueError("CKA position inventory changed")
        if len(c["probe_positions"]) != 8 or len(set(c["probe_positions"])) != 8:
            raise ValueError("probe position inventory changed")
        if (c["raw_case"].get("study_split") != "training"
                or c["raw_case"].get("split") != "train"):
            raise ValueError("audit attempted to consume route DEV")


def verify_bundle(protocol: dict[str, Any]) -> dict[str, Any]:
    if any(protocol.get(key) is not False for key in FLAGS):
        raise ValueError("nonqualification scope changed")
    for record in protocol["code"].values():
        check(record)
    payload = json.loads(check(protocol["data"]).read_text())
    edge = payload["edges"][protocol["edge"]]
    validate_splits(edge["cases"])
    for case in edge["cases"]:
        trace = case["capture"]["source_only_trace"]
        if (len(trace) != 1 or trace[0]["model_id"] != edge["source_alias"]
                or trace[0]["model_artifacts_sha256"] !=
                edge["source_model_spec"]["artifact_manifest"]["manifest_sha256"]):
            raise ValueError("source capture model provenance drift")
    if protocol["code"]["audit_driver.py"]["sha256"] != digest(Path(__file__)):
        raise ValueError("active audit code differs")
    return edge


def resources(protocol: dict[str, Any], output: Path) -> dict[str, Any]:
    uuid = protocol["gpu_uuid"]
    row = subprocess.check_output([
        "nvidia-smi", "-i", uuid, "--query-gpu=uuid,memory.free,memory.total",
        "--format=csv,noheader,nounits"], text=True).strip().split(", ")
    apps = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
        "--format=csv,noheader,nounits"], text=True).splitlines()
    owners = []
    for line in apps:
        gpu, pid, memory = [v.strip() for v in line.split(",")]
        if gpu == uuid:
            owners.append({"pid": int(pid), "mib": int(memory)})
    protected = protocol["protected_pid"]
    if any(item["pid"] not in {protected, os.getpid()} for item in owners):
        raise RuntimeError("unrecognized workload on selected GPU; preserving it")
    os.kill(protected, 0)
    free = int(row[1]) * 1024**2
    own = sum(p["mib"] * 1024**2 for p in owners if p["pid"] == os.getpid())
    if own > protocol["process_ceiling_bytes"]:
        raise RuntimeError("audit exceeded its GPU memory ceiling")
    disk = shutil.disk_usage(output).free
    if disk < 30 * 1024**3:
        raise RuntimeError("disk reserve exhausted")
    return {"free_bytes": free, "own_bytes": own, "owners": owners,
            "disk_free_bytes": disk, "gpu_uuid": uuid}


def acquire(protocol: dict[str, Any], output: Path) -> Any:
    lock = Path(protocol["lock"]["path"]).open("r+")
    stat = os.fstat(lock.fileno())
    if (stat.st_dev, stat.st_ino) != (protocol["lock"]["device"], protocol["lock"]["inode"]):
        raise ValueError("persistent lock identity changed")
    deadline = time.monotonic() + protocol["queue_timeout_seconds"]
    while True:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return lock
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError("existing experiment still owns GPU lock")
            event(output, "waiting_for_existing_experiment")
            time.sleep(30)


def capture_case(runtime: Any, case: dict[str, Any], torch: Any) -> tuple[Any, Any, dict[str, Any]]:
    import mesh_architectures as architectures
    import mesh_rendering as rendering
    import transfer_runtime as transfer
    import continuation_scoring as scoring

    source_saved = torch.load(check(case["capture"]["file"]), map_location="cpu", weights_only=True)
    if (source_saved["case_id"] != case["case_id"]
            or source_saved["article_sha256"] != case["article_sha256"]
            or source_saved["prefix_ids"] != case["source_render"]["prefix_ids"]
            or source_saved["source_geometry"] != case["source_render"]["geometry"]):
        raise ValueError("source capture identity/geometry drift")
    source_trace = case["capture"]["source_only_trace"]
    expected_source = case["capture"]["prefill_proof"]
    source_proof = scoring.validate_prefill(source_trace, case["source_render"]["prefix_ids"],
                                           purpose="source-prefix-capture")
    if source_proof != expected_source:
        raise ValueError("source prefill proof drift")
    rendered = rendering.render_natural(runtime.tokenizer, case["raw_case"])
    for field in ("prefix_ids", "geometry", "prefix_sha256", "continuation_ids"):
        if rendered[field] != case["target_render"][field]:
            raise ValueError(f"target render drift: {field}")
    cache = transfer.prefix_cache(runtime, rendered, "layer-audit-native-reference")
    proof = scoring.validate_prefill(runtime.trace, rendered["prefix_ids"],
                                    model_id=runtime.alias, purpose="layer-audit-native-reference")
    target = architectures.cache_to_content(cache, runtime.model)
    positions = sorted(set(case["cka_positions"] + case["probe_positions"]))
    plan = rendering.alignment_plan(source_saved["source_geometry"], rendered["geometry"])
    weights = plan.to_dense()[positions].to(runtime.device)
    source = source_saved["source"].to(device=runtime.device, dtype=torch.float32)
    if list(source.shape) != case["capture"]["shape"]:
        raise ValueError("source capture shape changed")
    aligned = torch.matmul(weights.unsqueeze(0), source)
    chosen = target[:, positions]
    if not bool(torch.isfinite(aligned).all()) or not bool(torch.isfinite(chosen).all()):
        raise ValueError("nonfinite aligned native cache")
    meta = {"case_id": case["case_id"], "article_sha256": case["article_sha256"],
            "audit_split": case["audit_split"], "positions": positions,
            "source_file": case["capture"]["file"], "native_prefill_proof": proof,
            "source_shape": list(source.shape), "target_shape": list(target.shape),
            "alignment_sha256": hashlib.sha256(weights.cpu().numpy().tobytes()).hexdigest()}
    return aligned, chosen, meta


def cka_scores(source: Any, target: Any, positions: list[int], case: dict[str, Any],
               torch: Any, metrics: Any) -> dict[str, Any]:
    rows = [positions.index(p) for p in case["cka_positions"]]
    x, y = source[:, rows], target[:, rows]
    sk, sv = x.chunk(2, dim=-1)
    tk, tv = y.chunk(2, dim=-1)
    # Independently standardize K and V block RMS for the descriptive joint score.
    def blocks(k: Any, v: Any) -> Any:
        return torch.cat([a / a.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6)
                          for a in (k, v)], dim=-1)
    bx, by = blocks(sk, sv), blocks(tk, tv)
    anchored = torch.cat((bx, bx[:1].expand_as(bx)), dim=-1)
    gen = torch.Generator(device="cpu").manual_seed(2026100117)
    perm = torch.randperm(len(rows), generator=gen).to(source.device)
    diagnostics = {name: metrics.masked_centered_linear_cka(xs, ys, torch)
                   for name, xs, ys in (("k", sk, tk), ("v", sv, tv),
                                         ("candidate_joint", bx, by), ("anchored_joint", anchored, by))}
    raw = {name: item["scores"] for name, item in diagnostics.items()}
    for name, xs, ys in (("k", sk, tk), ("v", sv, tv), ("anchored_joint", anchored, by)):
        null = metrics.masked_centered_linear_cka(xs[:, perm], ys, torch)
        diagnostics[name + "_null"] = null
        raw[name + "_null"] = null["scores"]
        raw[name + "_null_subtracted"] = [
            [None if a is None or b is None else a - b for a, b in zip(left, right)]
            for left, right in zip(raw[name], null["scores"])]
    return {"matrices": raw, "diagnostics": diagnostics}


def defined_matrix(matrix: list[list[Any]], mask: list[bool], torch: Any) -> Any:
    """Neutralize only FIT-declared constant channels for map selection."""
    rows = []
    for row in matrix:
        if len(row) != len(mask):
            raise ValueError("masked matrix geometry changed")
        values = []
        for value, defined in zip(row, mask):
            if defined:
                if value is None or not math.isfinite(value):
                    raise ValueError("informative channel statistic is undefined")
                values.append(value)
            else:
                if value is not None:
                    raise ValueError("constant channel statistic must remain undefined")
                values.append(0.0)
        rows.append(values)
    return torch.tensor(rows, dtype=torch.float64)


def compare_masked_documents(rows: list[Any], mapping: Any, baseline: Any,
                             mask: list[bool], torch: Any, metrics: Any, statistic: str = "r2") -> dict[str, Any]:
    matrices = [defined_matrix(row, mask, torch).tolist() for row in rows]
    layers = [i for i, defined in enumerate(mask) if defined]
    selected_per_layer = [sum(row[mapping.source_by_target[t]][t] for row in matrices) / len(rows)
                          if mask[t] else None for t in range(len(mask))]
    depth_per_layer = [sum(row[baseline.source_by_target[t]][t] for row in matrices) / len(rows)
                      if mask[t] else None for t in range(len(mask))]
    selected = [sum(row[mapping.source_by_target[t]][t] for t in layers) / len(layers)
                for row in matrices] if layers else []
    depth = [sum(row[baseline.source_by_target[t]][t] for t in layers) / len(layers)
             for row in matrices] if layers else []
    deltas = [a-b for a,b in zip(selected, depth)]
    return {"informative_target_layers": layers,
            "undefined_target_layers": [i for i, defined in enumerate(mask) if not defined],
            f"mapped_mean_{statistic}": sum(selected) / len(selected) if selected else None,
            f"depth_mean_{statistic}": sum(depth) / len(depth) if depth else None,
            "delta": sum(deltas) / len(deltas) if deltas else None,
            "layers_improved": sum(a is not None and b is not None and a > b
                                   for a, b in zip(selected_per_layer, depth_per_layer)),
            f"mapped_per_layer_{statistic}": selected_per_layer, f"depth_per_layer_{statistic}": depth_per_layer,
            "paired_document_deltas": deltas,
            "paired_document_bootstrap": metrics.paired_bootstrap_ci(deltas, seed=2026100117)
                                         if deltas else None}


def descriptive_matrix_mean(rows: list[Any]) -> dict[str, Any]:
    """Keep undefined cells explicit; never average only the convenient documents."""
    counts, means = [], []
    for source in range(len(rows[0])):
        row_counts, row_means = [], []
        for target in range(len(rows[0][source])):
            values = [row[source][target] for row in rows]
            defined = [value for value in values if value is not None]
            if any(not math.isfinite(value) for value in defined):
                raise ValueError("nonfinite descriptive matrix")
            row_counts.append(len(defined))
            row_means.append(sum(defined) / len(values) if len(defined) == len(values) else None)
        counts.append(row_counts)
        means.append(row_means)
    return {"scores": means, "defined_document_counts": counts, "documents": len(rows)}


def concatenate(samples: dict[str, tuple[Any, Any]], cases: list[dict[str, Any]],
                splits: set[str], torch: Any) -> tuple[Any, Any]:
    allowed = [c for c in cases if c["audit_split"] in splits]
    if not allowed or not splits <= {"fit", "selection", "validation"}:
        raise ValueError("unknown or empty audit split")
    return tuple(torch.cat([samples[c["case_id"]][i] for c in allowed], dim=1).cuda()
                 for i in (0, 1))  # type: ignore[return-value]


def _audit_numerics(protocol: dict[str, Any], edge: dict[str, Any], output: Path,
                    state: dict[str, Any]) -> None:
    import torch
    import transformers
    import layer_metrics as metrics
    import mesh_rendering as rendering
    import roster_runtime as roster

    torch.set_num_threads(8)
    torch.manual_seed(2026100117)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(protocol["allocator_limit_bytes"] / total)
    cases = edge["cases"]
    runtime = None
    samples: dict[str, tuple[Any, Any]] = {}
    cka: dict[str, dict[str, Any]] = {}
    mappings: dict[str, Any] = {}
    channel_policy: dict[str, Any] = {}
    try:
        event(output, "loading_native_recipient")
        runtime = roster.NativeRuntime(torch, transformers, rendering,
                                       {"models": {edge["target_alias"]: edge["target_model_spec"]}},
                                       edge["target_alias"], "cuda:0")
        before = roster.parameter_manifest(torch, runtime.model)
        write(output / "model-before.json", before)
        if before.get("finite") is not True:
            raise ValueError("recipient parameters are not finite")
        for phase, splits in (("discovery", {"fit", "selection"}), ("validation", {"validation"})):
            selected = [c for c in cases if c["audit_split"] in splits]
            for index, case in enumerate(selected):
                with torch.inference_mode():
                    source, target, meta = capture_case(runtime, case, torch)
                    probe = [meta["positions"].index(p) for p in case["probe_positions"]]
                    samples[case["case_id"]] = (source[:, probe].cpu(), target[:, probe].cpu())
                    sample_path = output / "samples" / (case["case_id"] + ".pt")
                    sample_path.parent.mkdir(exist_ok=True)
                    with sample_path.open("xb") as stream:
                        torch.save({"source": source.cpu(), "target": target.cpu(),
                                    "positions": meta["positions"]}, stream)
                    meta["samples"] = {"path": str(sample_path), "bytes": sample_path.stat().st_size,
                                       "sha256": digest(sample_path)}
                    # Preserve exact inputs and native/source proofs even when a
                    # representation statistic is mathematically undefined.
                    write(output / (case["case_id"] + "-capture.json"), {**meta, **FLAGS})
                    scores = cka_scores(source, target, meta["positions"], case, torch, metrics)
                cka[case["case_id"]] = scores
                write(output / (case["case_id"] + ".json"), {**meta, "cka": scores, **FLAGS})
                del source, target
                gc.collect()
                torch.cuda.empty_cache()
                event(output, "native_cache_capture", phase=phase, completed=index + 1,
                      total=len(selected), resources=resources(protocol, output))
            if phase == "discovery":
                xf, yf = concatenate(samples, cases, {"fit"}, torch)
                xs, ys = concatenate(samples, cases, {"selection"}, torch)
                event(output, "inner_layer_probe", candidate_pairs=edge["source_layers"] * edge["target_layers"])
                fitted = metrics.fit_centered_kernel_ridge_with_mask(xf, yf, torch)
                inner = metrics.evaluate_centered_kernel_ridge_with_mask(
                    fitted, xs, ys, torch, samples_per_document=8)
                write(output / "inner-probe.json", {"probe": inner, **FLAGS})
                if inner["unsupported_outer_variation"]:
                    raise ValueError("FIT-constant channel changed during inner selection")
                channel_policy = {name: inner[name] for name in
                                  ("fit_channel_defined", "fit_constant_expected_values")}
                selection = metrics.equal_weight_masked_selection_score(inner)
                score = torch.tensor(selection["scores"], dtype=torch.float64)
                mappings = {name: metrics.freeze_mapping(score.unsqueeze(0), torch, monotone=monotone)
                            for name, monotone in (("primary_monotone", True), ("independent", False))}
                # freeze_mapping sees one aggregate matrix; record the real fitting/selection units.
                mappings = {name: metrics.FrozenLayerMapping(m.source_by_target, m.strategy,
                            m.source_layers, m.target_layers, 32) for name, m in mappings.items()}
                cka_selection = torch.stack([
                    (defined_matrix(cka[c["case_id"]]["matrices"]["k"],
                                    channel_policy["fit_channel_defined"]["k"], torch) +
                     defined_matrix(cka[c["case_id"]]["matrices"]["v"],
                                    channel_policy["fit_channel_defined"]["v"], torch)) / 2
                    for c in cases if c["audit_split"] == "selection"])
                for name, monotone in (("descriptive_cka_monotone", True),
                                       ("descriptive_cka_independent", False)):
                    mappings[name] = metrics.freeze_mapping(cka_selection, torch, monotone=monotone)
                frozen = {"unix": time.time(), "mappings": {n: asdict(m) for n, m in mappings.items()},
                          "depth_baseline": edge["fixed_source_layer_map"], "selection_case_ids":
                          [c["case_id"] for c in cases if c["audit_split"] == "selection"],
                          "validation_not_read": True, "inner_probe": inner, "channel_policy": channel_policy,
                          "selection_score_policy": selection, **FLAGS}
                write(output / "FROZEN-MAPPINGS.json", frozen)
                del xf, yf, xs, ys, inner, score, fitted, selection
                gc.collect()
                torch.cuda.empty_cache()
        after = roster.parameter_manifest(torch, runtime.model)
        write(output / "model-after.json", after)
        if after.get("finite") is not True or before != after:
            raise ValueError("frozen recipient changed")
        cleanup = roster._final_cleanup(torch, runtime)
        runtime = None
        if not cleanup["strict_zero"]:
            raise RuntimeError("recipient release was not strict-zero")
        write(output / "recipient-release.json", cleanup)
        event(output, "outer_layer_probe_refit")
        xf, yf = concatenate(samples, cases, {"fit", "selection"}, torch)
        xv, yv = concatenate(samples, cases, {"validation"}, torch)
        fitted = metrics.fit_centered_kernel_ridge_with_mask(xf, yf, torch)
        outer = metrics.evaluate_centered_kernel_ridge_with_mask(
            fitted, xv, yv, torch, samples_per_document=8)
        write(output / "outer-probe.json", {"probe": outer, **FLAGS})
        if (outer["unsupported_outer_variation"] or any(outer[name] != value
                                                       for name, value in channel_policy.items())):
            raise ValueError("FIT-frozen channel policy changed during refit or outer validation")
        baseline = metrics.FrozenLayerMapping(tuple(edge["fixed_source_layer_map"]), "normalized_depth",
                                             edge["source_layers"], edge["target_layers"], 0)
        result: dict[str, Any] = {"edge": protocol["edge"], "frozen_mappings_sha256":
            digest(output / "FROZEN-MAPPINGS.json"), "outer_probe": jsonable(outer),
            "primary": "primary_monotone", "baseline": asdict(baseline), "comparisons": {},
            "interpretation": "Previously exposed TRAIN articles; probe-internal validation only. "
            "No recipient continuation or answer-quality conclusion; no globally optimal map claim.", **FLAGS}
        result["channel_policy"] = channel_policy
        result["execution_domain"] = "FP16 checkpoint load then FP32 eager execution; not original BF16 weights"
        result["validation_cka_mean_matrices"] = {
            kind: descriptive_matrix_mean([cka[c["case_id"]]["matrices"][kind]
                                           for c in cases if c["audit_split"] == "validation"])
            for kind in next(iter(cka.values()))["matrices"]}
        for name, mapping in mappings.items():
            comparison: dict[str, Any] = {"mapping": asdict(mapping)}
            for kind in ("k", "v"):
                mask = channel_policy["fit_channel_defined"][kind]
                comparison[kind] = compare_masked_documents(
                    outer["document_" + kind + "_r2"], mapping, baseline, mask, torch, metrics)
                layers = comparison[kind]["informative_target_layers"]
                comparison[kind]["anchor_mean_r2"] = (
                    sum(outer["anchor_" + kind + "_r2"][t] for t in layers) / len(layers)
                    if layers else None)
                comparison[kind]["mapped_minus_anchor_r2"] = (
                    comparison[kind]["mapped_mean_r2"] - comparison[kind]["anchor_mean_r2"]
                    if layers else None)
                # Retain prediction errors for all channels, including constants.
                for metric_name in ("squared_error", "max_absolute_error"):
                    values = outer[kind + "_" + metric_name]
                    comparison[kind]["mapped_" + metric_name + "_by_layer"] = [
                        values[mapping.source_by_target[t]][t] for t in range(len(mask))]
                    comparison[kind]["depth_" + metric_name + "_by_layer"] = [
                        values[baseline.source_by_target[t]][t] for t in range(len(mask))]
                comparison[kind + "_cka"] = compare_masked_documents(
                    [cka[c["case_id"]]["matrices"][kind] for c in cases
                     if c["audit_split"] == "validation"], mapping, baseline, mask, torch, metrics, "cka")
                comparison[kind + "_cka"]["statistic"] = "CKA"
            result["comparisons"][name] = comparison
        write(output / "result.json", result)
        del xf, yf, xv, yv, outer, fitted
        samples.clear()
        gc.collect()
        torch.cuda.empty_cache()
    finally:
        state["runtime"] = runtime


def run_audit(protocol: dict[str, Any], edge: dict[str, Any], output: Path) -> None:
    import torch
    import roster_runtime as roster

    state: dict[str, Any] = {}
    primary = None
    cleanup_error = None
    try:
        _audit_numerics(protocol, edge, output, state)
    except BaseException as exc:
        primary = {"error": repr(exc), "traceback": traceback.format_exc()}
        traceback.clear_frames(exc.__traceback__)
    try:
        cleanup = roster._final_cleanup(torch, state.pop("runtime", None))
        write(output / "cleanup.json", cleanup)
        if not cleanup["strict_zero"]:
            raise RuntimeError("final CUDA release was not strict-zero")
    except BaseException as exc:
        cleanup_error = {"error": repr(exc), "traceback": traceback.format_exc()}
        traceback.clear_frames(exc.__traceback__)
        write(output / "cleanup-error.json", cleanup_error)
    if primary is not None:
        write(output / "primary-error.json", primary)
        raise RuntimeError(primary["error"])
    if cleanup_error is not None:
        raise RuntimeError(cleanup_error["error"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if digest(args.protocol) != args.sha256:
        raise ValueError("protocol hash mismatch")
    protocol = json.loads(args.protocol.read_text())
    edge = verify_bundle(protocol)
    if args.validate_only:
        print(json.dumps({"validated": True, "edge": protocol["edge"], "cuda_initialized": False}))
        return
    output = Path(protocol["output"])
    output.mkdir(parents=True, exist_ok=False)
    write(output / "RUN.json", {"pid": os.getpid(), "unix": time.time(),
        "protocol_sha256": args.sha256, "ordered_cases_sha256": canonical(edge["cases"]), **FLAGS})
    lock = None
    try:
        lock = acquire(protocol, output)
        admitted = resources(protocol, output)
        if admitted["free_bytes"] < protocol["minimum_free_bytes"]:
            raise RuntimeError("insufficient free GPU memory at admission")
        write(output / "admission.json", admitted)
        os.environ["CUDA_VISIBLE_DEVICES"] = protocol["gpu_uuid"]
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["HF_HUB_OFFLINE"] = "1"
        def timeout(_signum: int, _frame: Any) -> None:
            raise TimeoutError("bounded layer audit runtime exhausted")
        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(protocol["runtime_timeout_seconds"])
        run_audit(protocol, edge, output)
        signal.alarm(0)
        write(output / "DONE.json", {"unix": time.time(), "result_sha256": digest(output / "result.json"), **FLAGS})
    except BaseException as exc:
        write(output / "FAILED.json", {"unix": time.time(), "error": repr(exc),
                                      "traceback": traceback.format_exc(), **FLAGS})
        raise
    finally:
        signal.alarm(0)
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    main()
