from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence


CONFIG_SCHEMA = "qwen-granite-1536-train-fit-config/v1"
RESULT_SCHEMA = "qwen-granite-1536-train-fit-result/v1"
BASE_DRIVER_SHA256 = "6b9069aa1f1b50adc7e6b5c3835f73c468bdd0223fefe5d14c9726a4a5b15618"
BASE_CONFIG_SHA256 = "b57941c96eb71185cb12e1285b6154045de695f693c120e3f4573637ab6308b2"
PLAN_SHA256 = "44696433ab13294836812f6b3f85e3f3b989270b0c6af848c73d1f322735f2bf"
INPUTS_SHA256 = "e7cb45cea8552c09c6d65baffafa3c93240236fa27f4ee8eebdc19c2df9bc29b"
PLAN_REVIEW_SHA256 = "80d81b441d75c4c2e8b6e2ee284df668e33ad84e98b3f7f95d11de89c74c7908"
PREPARER_REVIEW_SHA256 = (
    "ca2f343f7d1e2d4771b35836d34ade49f6f4ae32dde1bfd2527889204cc713e2"
)
OUTPUT_ROOT = (
    "/home/ubuntu/model-mesh-20260926/qwen-granite-1536-train-fit-v1/attempt-v1"
)
LABELS = ("current_endpoint_00576", "extended_endpoint_01536")
TIMEOUT = 1800
INNER_TIMEOUT = 1680
SEED = 2026100222
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "base_driver",
    "base_config",
    "selection",
    "operative_source_manifest",
    "dependencies",
    "data_acceptance",
    "plan",
    "prospective_inputs",
    "prospective_plan_review",
    "preparer_review",
    "code_review",
    "comparator",
    "code",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "flags",
}


class TrainFitError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def check(value: Mapping[str, Any]) -> Path:
    path = Path(str(value.get("path", "")))
    if not path.is_absolute() or set(value) != {"path", "bytes", "sha256"}:
        raise TrainFitError(f"bound file fields changed: {path}")
    try:
        before = path.lstat()
    except OSError as error:
        raise TrainFitError(f"bound file missing: {path}") from error
    if path.is_symlink() or not path.is_file():
        raise TrainFitError(f"bound file missing: {path}")
    if before.st_size != value.get("bytes") or sha256(path) != value.get("sha256"):
        raise TrainFitError(f"bound file changed: {path}")
    after = path.lstat()
    if (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size) != (
        after.st_dev,
        after.st_ino,
        after.st_mtime_ns,
        after.st_size,
    ):
        raise TrainFitError(f"bound file changed while reading: {path}")
    return path


def same_content(left: Any, right: Mapping[str, Any]) -> bool:
    return (
        isinstance(left, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not False for key in FLAGS):
        raise TrainFitError(f"{label} flags changed")


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise TrainFitError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate_config(
    config: Mapping[str, Any], path: Path, claimed: str
) -> dict[str, Any]:
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or sha256(path) != claimed
    ):
        raise TrainFitError("config contract or SHA changed")
    if (
        config.get("worker_id") != "gh200"
        or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("output_root") != OUTPUT_ROOT
        or config.get("flags") != FLAGS
        or set(config.get("code", {})) != {"driver", "launcher", "collector"}
    ):
        raise TrainFitError("fixed runtime contract changed")
    for key in TOP_KEYS - {
        "schema",
        "worker_id",
        "seed",
        "output_root",
        "timeout_seconds",
        "inner_timeout_seconds",
        "flags",
        "code",
    }:
        check(config[key])
    for record in config["code"].values():
        check(record)
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise TrainFitError("active driver is not bound")
    if (
        config["base_driver"].get("sha256") != BASE_DRIVER_SHA256
        or config["base_config"].get("sha256") != BASE_CONFIG_SHA256
    ):
        raise TrainFitError("accepted evaluation runtime changed")
    base_config_path = check(config["base_config"])
    base_config = json.loads(base_config_path.read_text())
    if base_config.get(
        "schema"
    ) != "qwen-granite-coverage-960-evaluation-config/v1" or not same_content(
        base_config.get("code", {}).get("driver"), config["base_driver"]
    ):
        raise TrainFitError("accepted base config schema changed")
    # The accepted validator binds its own immutable deployed path.  Load that
    # exact path after proving its bytes equal the staged transport copy.
    base = load_module(
        "accepted_qwen_coverage_eval", check(base_config["code"]["driver"])
    )
    base_validation = base.validate_config(
        base_config, base_config_path, config["base_config"]["sha256"]
    )

    if (
        config["plan"].get("sha256") != PLAN_SHA256
        or config["prospective_inputs"].get("sha256") != INPUTS_SHA256
        or config["prospective_plan_review"].get("sha256") != PLAN_REVIEW_SHA256
        or config["preparer_review"].get("sha256") != PREPARER_REVIEW_SHA256
    ):
        raise TrainFitError("prospective protocol binding changed")
    prospective = json.loads(check(config["prospective_inputs"]).read_text())
    plan_review = json.loads(check(config["prospective_plan_review"]).read_text())
    preparer_review = json.loads(check(config["preparer_review"]).read_text())
    if (
        prospective.get("schema") != "qwen-granite-1536-train-fit-prospective-inputs/v1"
        or prospective.get("diagnostic", {}).get("cases") != 64
        or prospective.get("diagnostic", {}).get("scope") != "TRAIN-only fit diagnostic"
        or prospective.get("diagnostic", {}).get("classification")
        != "TRAIN_FIT_DIAGNOSTIC_COMPLETE_UNQUALIFIED"
        or prospective.get("diagnostic", {}).get("optimizer_or_training_allowed")
        is not False
        or prospective.get("diagnostic", {}).get("new_source_capture_allowed")
        is not False
    ):
        raise TrainFitError("prospective diagnostic contract changed")
    false_flags(prospective.get("flags", {}), "prospective inputs")
    if (
        plan_review.get("schema")
        != "qwen-granite-1536-train-fit-prospective-plan-review/v1"
        or plan_review.get("verdict") != "APPROVE_FIXED_TRAIN_ONLY_FIT_DIAGNOSTIC_PLAN"
        or plan_review.get("approved") is not True
        or plan_review.get("gpu_execution_approved") is not False
        or not same_content(plan_review.get("plan"), config["plan"])
        or not same_content(
            plan_review.get("prospective_inputs"), config["prospective_inputs"]
        )
    ):
        raise TrainFitError("prospective plan review changed")
    false_flags(plan_review, "prospective plan review")
    if (
        preparer_review.get("schema")
        != "qwen-granite-1536-train-fit-data-preparer-review/v1"
        or preparer_review.get("verdict") != "APPROVE_TRAIN_ONLY_DATA_PREPARER"
        or preparer_review.get("approved") is not True
        or not same_content(preparer_review.get("plan"), config["plan"])
        or not same_content(
            preparer_review.get("prospective_inputs"), config["prospective_inputs"]
        )
        or not same_content(
            preparer_review.get("prospective_plan_review"),
            config["prospective_plan_review"],
        )
    ):
        raise TrainFitError("data preparer review changed")
    false_flags(preparer_review, "data preparer review")

    selection = json.loads(check(config["selection"]).read_text())
    source = json.loads(check(config["operative_source_manifest"]).read_text())
    dependencies = json.loads(check(config["dependencies"]).read_text())
    acceptance = json.loads(check(config["data_acceptance"]).read_text())
    if (
        selection.get("schema") != "qwen-granite-1536-train-fit-selection/v1"
        or selection.get("case_count") != 64
        or selection.get("selection_seed") != 2026100301
        or selection.get("runtime_seed") != SEED
        or selection.get("dev_or_validation_rows_accessed") is not False
        or selection.get("loss_or_metric_outcomes_read") is not False
        or len(selection.get("cases", [])) != 64
        or len(selection.get("records", [])) != 64
        or [row.get("id") for row in selection["cases"]]
        != selection.get("selected_ids")
        or selection.get("selected_ids_sha256")
        != canonical(selection.get("selected_ids"))
        or selection.get("records_sha256") != canonical(selection.get("records"))
        or selection.get("case_records_sha256") != canonical(selection.get("cases"))
    ):
        raise TrainFitError("frozen TRAIN selection changed")
    false_flags(selection, "selection")
    indexed_cases = {case["id"]: case for case in selection["cases"]}
    if (
        len(indexed_cases) != 64
        or len({case.get("article_sha256") for case in selection["cases"]}) != 64
    ):
        raise TrainFitError("selected TRAIN identities changed")
    counts: dict[tuple[str, str], int] = {}
    for record, case in zip(selection["records"], selection["cases"], strict=True):
        donor_case = indexed_cases.get(record.get("wrong_source_case_id"))
        if (
            record.get("case_id") != case.get("id")
            or record.get("case_record_sha256") != canonical(case)
            or record.get("render_checks") != case.get("render_checks")
            or case.get("split") != "train"
            or case.get("study_split") != "training"
            or not isinstance(donor_case, Mapping)
            or donor_case.get("prefix_bucket") != case.get("prefix_bucket")
            or donor_case.get("article_sha256") == case.get("article_sha256")
            or record.get("wrong_source_article_sha256")
            != donor_case.get("article_sha256")
        ):
            raise TrainFitError("selected TRAIN case changed")
        key = (
            str(case.get("prefix_bucket")),
            str(case.get("granite_prefix_quantile_stratum")),
        )
        counts[key] = counts.get(key, 0) + 1
    if len(counts) != 8 or set(counts.values()) != {8}:
        raise TrainFitError("selected TRAIN balance changed")
    if (
        source.get("schema")
        != "qwen-granite-1536-train-fit-operative-source-manifest/v1"
        or source.get("cases") != 64
        or source.get("training_cases") != 64
        or source.get("dev_cases") != 0
        or source.get("source_tensor_values_read") is not False
        or source.get("historical_source_files_rehashed") != 0
        or source.get("case_ids") != selection.get("selected_ids")
        or source.get("case_ids_sha256") != selection.get("selected_ids_sha256")
        or len(source.get("records", [])) != 64
    ):
        raise TrainFitError("operative TRAIN source manifest changed")
    false_flags(source, "operative source manifest")
    for record, selected in zip(source["records"], selection["records"], strict=True):
        if (
            record.get("case_id") != selected.get("case_id")
            or record.get("article_sha256") != selected.get("article_sha256")
            or record.get("study_split") != "training"
            or record.get("provenance") != "coverage_960_new_source_capture"
            or record.get("dtype") != "torch.float32"
            or record.get("shape", [None, None, None])[0::2] != [36, 2048]
            or not isinstance(record.get("stat_identity"), Mapping)
            or not isinstance(record.get("file"), Mapping)
        ):
            raise TrainFitError("operative source record changed")
    if (
        dependencies.get("schema") != "qwen-granite-1536-train-fit-dependencies/v1"
        or not same_content(dependencies.get("selection"), config["selection"])
        or not same_content(
            dependencies.get("operative_source_manifest"),
            config["operative_source_manifest"],
        )
        or dependencies.get("dev_rows_read_for_selection") is not False
        or dependencies.get("source_tensor_values_read") is not False
    ):
        raise TrainFitError("selection dependencies changed")
    false_flags(dependencies, "dependencies")
    if (
        acceptance.get("schema")
        != "qwen-granite-1536-train-fit-data-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_FROZEN_TRAIN_FIT_COHORT"
        or acceptance.get("approved") is not True
        or acceptance.get("cases") != 64
        or acceptance.get("training_only") is not True
        or not same_content(acceptance.get("selection"), config["selection"])
        or not same_content(
            acceptance.get("operative_source_manifest"),
            config["operative_source_manifest"],
        )
        or not same_content(acceptance.get("dependencies"), config["dependencies"])
    ):
        raise TrainFitError("TRAIN cohort not independently accepted")
    false_flags(acceptance, "data acceptance")
    review = json.loads(check(config["code_review"]).read_text())
    if (
        review.get("schema") != "qwen-granite-1536-train-fit-code-review/v1"
        or review.get("verdict") != "APPROVE_FIXED_TRAIN_FIT_RUNTIME"
        or review.get("approved") is not True
        or not same_content(review.get("driver"), config["code"]["driver"])
        or not same_content(review.get("launcher"), config["code"]["launcher"])
        or not same_content(review.get("collector"), config["code"]["collector"])
        or not same_content(review.get("comparator"), config["comparator"])
        or not same_content(review.get("plan"), config["plan"])
        or not same_content(
            review.get("prospective_inputs"), config["prospective_inputs"]
        )
        or not same_content(review.get("data_acceptance"), config["data_acceptance"])
        or not same_content(review.get("base_driver"), config["base_driver"])
        or not same_content(review.get("base_config"), config["base_config"])
    ):
        raise TrainFitError("runtime code not independently approved")
    false_flags(review, "code review")
    source_by_id = {row["case_id"]: row for row in source["records"]}
    donor = {
        row["case_id"]: row["wrong_source_case_id"] for row in selection["records"]
    }
    return {
        "base": base,
        "base_config": base_config,
        "base_validation": base_validation,
        "selection": selection,
        "cases": selection["cases"],
        "source_by_id": source_by_id,
        "donor": donor,
    }


def native_references(
    base: Any,
    base_config: Mapping[str, Any],
    inputs: Mapping[str, Any],
    runtime: Any,
    out: Path,
    mods: Mapping[str, Any],
    torch: Any,
    resources: Path,
) -> dict[str, Any]:
    refs: dict[str, Any] = {}
    written = 0
    for index, case in enumerate(inputs["cases"]):
        logits = cpu = None
        try:
            rendered = mods["fit_probe"]._render(runtime, case, mods["mesh_rendering"])
            logits = mods["transfer_runtime"].continuation_logits(
                runtime, rendered, purpose="frozen_train_native_full"
            )
            proof = mods["continuation_scoring"].validate_execution(
                runtime.trace,
                len(rendered["prefix_ids"]),
                rendered["continuation_ids"],
                execution_kind="native_full",
                prefix_ids=rendered["prefix_ids"],
                model_id="granite",
                purpose="frozen_train_native_full",
            )
            cpu = logits.detach().float().cpu()
            if list(cpu.shape) != [1, 64, 49159] or not bool(torch.isfinite(cpu).all()):
                raise TrainFitError("native reference logits changed")
            estimate = int(cpu.numel() * cpu.element_size()) + (2 << 20)
            if written + estimate > 1 << 30 or shutil.disk_usage(
                out
            ).free < estimate + (30 << 30):
                raise TrainFitError("native reference budget changed")
            path = out / f"{index:02d}.pt"
            with path.open("xb") as stream:
                torch.save(
                    {
                        "schema": "qwen-granite-1536-train-fit-native-reference/v1",
                        "case_id": case["id"],
                        "article_sha256": case["article_sha256"],
                        "logits": cpu,
                        "target_ids": rendered["target_ids"],
                        "trace": list(runtime.trace),
                        "execution_proof": proof,
                    },
                    stream,
                )
            file = base.binding(path)
            written += file["bytes"]
            refs[case["id"]] = {
                "file": file,
                "logits": cpu,
                "target_ids_sha256": base.canonical(rendered["target_ids"]),
                "trace": list(runtime.trace),
                "execution_proof": proof,
                "shape": list(cpu.shape),
                "dtype": str(cpu.dtype),
            }
            base.append(
                resources,
                base.resource_row(base_config, torch, f"native-reference-{index + 1}"),
            )
        finally:
            logits = cpu = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    manifest = {
        "schema": "qwen-granite-1536-train-fit-native-reference-manifest/v1",
        "records": [
            {
                "case_id": case["id"],
                **{k: v for k, v in refs[case["id"]].items() if k != "logits"},
            }
            for case in inputs["cases"]
        ],
        "files": 64,
        "bytes": written,
        **FLAGS,
    }
    manifest_binding = base.write(out / "references.json", manifest)
    freeze = base.write(
        out / "NATIVE-REFERENCES-FROZEN.json",
        {
            "schema": "qwen-granite-1536-train-fit-native-references-frozen/v1",
            "manifest": manifest_binding,
            "cases": 64,
            "bytes": written,
            "candidate_evaluation_observed": False,
            **FLAGS,
        },
    )
    return {"rows": refs, "manifest": manifest_binding, "freeze": freeze}


def evaluate_candidate(
    label: str,
    adapter: Any,
    untrained: Any,
    runtime: Any,
    base: Any,
    base_config: Mapping[str, Any],
    inputs: Mapping[str, Any],
    refs: Mapping[str, Any],
    out: Path,
    mods: Mapping[str, Any],
    torch: Any,
    resources: Path,
    roster: Any,
) -> dict[str, Any]:
    rows = []
    path = out / f"{label}-measurements.jsonl"
    started = time.perf_counter()
    before = mods["fit_probe"]._manifest(torch, roster, adapter)
    before_binding = base.write(out / f"{label}-adapter-before.json", before)
    selection_by_id = {row["case_id"]: row for row in inputs["selection"]["records"]}
    for index, case in enumerate(inputs["cases"]):
        correct = wrong = None
        try:
            correct_record = inputs["source_by_id"][case["id"]]
            correct_before = base.stat_identity(base.stat_check(correct_record["file"]))
            correct = base.load_source(correct_record, torch)
            if (
                base.stat_identity(base.stat_check(correct_record["file"]))
                != correct_before
            ):
                raise TrainFitError("correct source changed while loading")
            wrong_id = inputs["donor"][case["id"]]
            wrong_record = inputs["source_by_id"][wrong_id]
            wrong_before = base.stat_identity(base.stat_check(wrong_record["file"]))
            wrong = base.load_source(wrong_record, torch)
            if (
                base.stat_identity(base.stat_check(wrong_record["file"]))
                != wrong_before
            ):
                raise TrainFitError("wrong source changed while loading")
            raw = mods["fit_probe"]._measure(
                runtime,
                case,
                {"cases": inputs["cases"]},
                {},
                {case["id"]: correct, wrong_id: wrong},
                refs,
                adapter,
                untrained,
                wrong_id,
                base_config,
                mods,
                torch,
            )
            row = base.normalized_row(raw, case["prefix_bucket"])
            row.update(
                {
                    "scope": "training_fit_diagnostic",
                    "granite_prefix_quantile_stratum": case[
                        "granite_prefix_quantile_stratum"
                    ],
                    "selection": selection_by_id[case["id"]],
                }
            )
            base.append(path, row)
            rows.append(row)
            base.append(
                resources,
                base.resource_row(base_config, torch, f"case-{label}-{index + 1}"),
            )
        finally:
            correct = wrong = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    after = mods["fit_probe"]._manifest(torch, roster, adapter)
    if after != before:
        raise TrainFitError(f"{label} adapter changed")
    after_binding = base.write(out / f"{label}-adapter-after.json", after)
    return {
        "label": label,
        "rows": 64,
        "measurements": base.binding(path),
        "adapter_before": before_binding,
        "adapter_after": after_binding,
        "adapter_frozen": True,
        "evaluation_seconds": time.perf_counter() - started,
        "case_ids": [row["case_id"] for row in rows],
        **FLAGS,
    }


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    inputs = validate_config(config, config_path, claimed)
    base = inputs["base"]
    base_config = inputs["base_config"]
    if str(output) != str(Path(OUTPUT_ROOT) / "run-v1"):
        raise TrainFitError("output path changed")
    base.prepare_output(output)
    run = output
    base.write(
        run / "RUN.json",
        {
            "schema": "qwen-granite-1536-train-fit-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "gh200",
        },
    )
    mods = base.load_helpers(base_config)
    admission = base.resource_snapshot(base_config, admission=True)
    if admission["free_disk_bytes"] < (1 << 30) + (30 << 30):
        raise TrainFitError("disk admission changed")
    base.write(
        run / "admission.json",
        {"schema": "qwen-granite-1536-train-fit-admission/v1", **admission},
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != base_config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise TrainFitError("CUDA environment changed")
    import torch
    import transformers

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        base_config["cuda"]["allocator_limit_bytes"] / total, 0
    )
    base.write(
        run / "runtime-controls.json",
        {
            "schema": "qwen-granite-1536-train-fit-runtime-controls/v1",
            "seed": SEED,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            **FLAGS,
        },
    )
    resources = run / "resources.jsonl"
    native_dir = run / "native"
    native_dir.mkdir()
    evaluation = run / "evaluation"
    evaluation.mkdir()
    runtime = adapter = untrained = None
    primary = None
    checkpoint_names = (
        "current_endpoint_00576_checkpoint",
        "extended_endpoint_01536_checkpoint",
        "seeded_untrained_checkpoint",
    )
    checkpoint_before = {
        name: base.stat_identity(base.stat_check(base_config[name]))
        for name in checkpoint_names
    }
    if checkpoint_before != inputs["base_validation"]["checkpoint_stats"]:
        raise TrainFitError("accepted checkpoint stat identity changed")
    try:
        roster = mods["roster_runtime"]
        manifest = json.loads(base.check(base_config["manifest"]).read_text())
        runtime = mods["selected_layer_training"].build_bf16_runtime(
            manifest["models"]["granite"],
            torch=torch,
            transformers=transformers,
            rendering=mods["mesh_rendering"],
            roster=roster,
        )
        roster._validate_execution_domain(torch, runtime.model)
        model_before = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        accepted = json.loads(
            base.check(base_config["accepted_target_model_manifest"]).read_text()
        )
        if model_before != accepted:
            raise TrainFitError("Granite model manifest changed")
        base.write(run / "model-before.json", model_before)
        base.append(
            resources, base.resource_row(base_config, torch, "target-model-loaded")
        )
        native = native_references(
            base, base_config, inputs, runtime, native_dir, mods, torch, resources
        )
        base.append(
            resources, base.resource_row(base_config, torch, "native-references-frozen")
        )
        untrained = base.load_adapter(
            base_config, "seeded_untrained", mods, torch, roster
        )
        untrained_before = mods["fit_probe"]._manifest(torch, roster, untrained)
        untrained_before_binding = base.write(
            evaluation / "seeded-untrained-before.json", untrained_before
        )
        results = {}
        for label in LABELS:
            adapter = base.load_adapter(base_config, label, mods, torch, roster)
            base.append(
                resources,
                base.resource_row(base_config, torch, f"candidate-{label}-loaded"),
            )
            results[label] = evaluate_candidate(
                label,
                adapter,
                untrained,
                runtime,
                base,
                base_config,
                inputs,
                native["rows"],
                evaluation,
                mods,
                torch,
                resources,
                roster,
            )
            adapter.to("cpu")
            adapter = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            base.append(
                resources,
                base.resource_row(base_config, torch, f"candidate-{label}-complete"),
            )
        untrained_after = mods["fit_probe"]._manifest(torch, roster, untrained)
        if untrained_after != untrained_before:
            raise TrainFitError("seeded control changed")
        untrained_after_binding = base.write(
            evaluation / "seeded-untrained-after.json", untrained_after
        )
        model_after = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        base.write(run / "model-after.json", model_after)
        if model_after != model_before:
            raise TrainFitError("Granite model changed")
        base.append(resources, base.resource_row(base_config, torch, "completed"))
        untrained.to("cpu")
        untrained = None
        gc.collect()
        cleanup = mods["fit_probe"]._cleanup(
            torch, roster, runtime, run / "cleanup.json"
        )
        runtime = None
        checkpoint_after = {
            name: base.stat_identity(base.stat_check(base_config[name]))
            for name in checkpoint_names
        }
        if checkpoint_after != checkpoint_before:
            raise TrainFitError("checkpoint identity changed")
        identities = base.write(
            run / "checkpoint-identities.json",
            {
                "schema": "qwen-granite-1536-train-fit-checkpoint-identities/v1",
                "before": checkpoint_before,
                "after": checkpoint_after,
                "unchanged": True,
                **FLAGS,
            },
        )
        inventory = base.write(
            run / "tensor-inventory.json",
            {
                "schema": "qwen-granite-1536-train-fit-tensor-inventory/v1",
                "records": [
                    {"case_id": case["id"], "file": native["rows"][case["id"]]["file"]}
                    for case in inputs["cases"]
                ],
                "files": 64,
                "bytes": sum(row["file"]["bytes"] for row in native["rows"].values()),
                **FLAGS,
            },
        )
        result = {
            "schema": RESULT_SCHEMA,
            "config_sha256": claimed,
            "classification": "TRAIN_FIT_DIAGNOSTIC_COMPLETE_UNQUALIFIED",
            "training_only": True,
            "comparator": config["comparator"],
            "selection": config["selection"],
            "operative_source_manifest": config["operative_source_manifest"],
            "native_references": native["manifest"],
            "native_references_frozen": native["freeze"],
            "tensor_inventory": inventory,
            "checkpoint_identities": identities,
            "seeded_untrained_before": untrained_before_binding,
            "seeded_untrained_after": untrained_after_binding,
            "seeded_untrained_frozen": True,
            "evaluations": results,
            "resources": base.binding(resources),
            "model_before": base.binding(run / "model-before.json"),
            "model_after": base.binding(run / "model-after.json"),
            "cleanup": base.binding(run / "cleanup.json"),
            "strict_zero": cleanup["strict_zero"],
            "evaluation_rows": 128,
            "training_performed": False,
            "dev_evaluation_performed": False,
            **FLAGS,
        }
        rb = base.write(run / "result.json", result)
        base.write(
            run / "WORK-COMPLETE.json",
            {
                "schema": "qwen-granite-1536-train-fit-work-complete/v1",
                "pid": os.getpid(),
                "completed_unix": time.time(),
                "config_sha256": claimed,
                "result": rb,
                "flags": FLAGS,
            },
        )
        return result
    except BaseException as error:
        primary = error
        try:
            base.write(
                run / "primary-error.json",
                {
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "traceback": traceback.format_exc(),
                    **FLAGS,
                },
            )
        except BaseException:
            pass
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        for value in (adapter, untrained):
            if value is not None:
                try:
                    value.to("cpu")
                except BaseException:
                    pass
        adapter = untrained = None
        gc.collect()
        if runtime is not None:
            try:
                mods["fit_probe"]._cleanup(
                    torch,
                    mods["roster_runtime"],
                    runtime,
                    run / "cleanup-error-state.json",
                )
            except BaseException as cleanup_error:
                try:
                    base.write(
                        run / "cleanup-error.json",
                        {
                            "error_type": type(cleanup_error).__name__,
                            "error_message": str(cleanup_error),
                            "primary_error": type(primary).__name__
                            if primary
                            else None,
                            **FLAGS,
                        },
                    )
                except BaseException:
                    pass


def validate_only(config_path: Path, claimed: str) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    inputs = validate_config(config, config_path, claimed)
    imported = sorted(inputs["base"].load_helpers(inputs["base_config"]))
    import torch

    if torch.cuda.is_initialized():
        raise TrainFitError("CPU validation initialized CUDA")
    return {
        "schema": "qwen-granite-1536-train-fit-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "gpu_started": False,
        "imported_helpers": imported,
        "training_cases_verified": 64,
        "dev_source_tensors_loaded": 0,
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }


def install_signal_handlers() -> dict[signal.Signals, Any]:
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    previous = {item: signal.getsignal(item) for item in signals}

    def stop(signum: int, _frame: Any) -> None:
        raise TrainFitError(f"received signal {signum}")

    for item in signals:
        signal.signal(item, stop)
    return previous


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    if args.validate_only:
        print(
            json.dumps(validate_only(args.config, args.config_sha256), sort_keys=True)
        )
        return 0
    previous = install_signal_handlers()
    signal.setitimer(signal.ITIMER_REAL, INNER_TIMEOUT)
    try:
        execute(args.config, args.config_sha256, args.output)
    except BaseException as error:
        failed = args.output.parent / "FAILED.json"
        if args.output.exists():
            failed = args.output / "FAILED.json"
        try:
            failed.parent.mkdir(parents=True, exist_ok=True)
            with failed.open("x") as stream:
                json.dump(
                    {
                        "schema": "qwen-granite-1536-train-fit-failed/v1",
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        **FLAGS,
                    },
                    stream,
                    sort_keys=True,
                )
        except BaseException:
            pass
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for item, handler in previous.items():
            signal.signal(item, handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
