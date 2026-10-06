"""Frozen evaluation-only Qwen3-to-Granite held-out generalization phase."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping

CONFIG_SCHEMA = "qwen-granite-generalization-config/v1"
RESULT_SCHEMA = "qwen-granite-generalization-result/v1"
SEED = 2026100222
TIMEOUT = 1800
INNER_TIMEOUT = 1680
PLAN_SHA256 = "420d44399835ac44657ac09f7826f8a35934aaa4da73a8cbd44a06dd099b6336"
DATA_SHA256 = "349df740d1fea4ca2a0bfb42afc34ccc9801e7e306efe051664fe8c62347d5fb"
FIT_RESULT_SHA256 = "2f90b5cfdeeafe36da49139c3a5d4756eda7c5625e2505441df3ce2b206cb827"
FIT_PHYSICAL_SHA256 = "00d1da66511d4747a4bd7d1ed0dcd041040759d83aa24f2483b81ea41dbd2a49"
FIT_CONFIG_SHA256 = "4c3cf66090d899f67e61c91c8684e431ed0191a7c9eb88aafc499419b92c31ae"
DIMENSIONS = {
    "source_layers": 36,
    "source_width": 2048,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
MAPPING = tuple(round(i * 35 / 39) for i in range(40))
LABELS = ("initialized_start", "fit_endpoint")
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
HELPER_ORDER = (
    "resource_guard",
    "roster_runtime",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "mesh_adapter",
    "transfer_controls",
    "transfer_runtime",
    "selected_layer_training",
    "fit_probe",
)
CHECKPOINTS = {
    "initialized_start": (
        "initialized_checkpoint",
        "initialized_metadata",
        "initialized-start",
        0,
    ),
    "fit_endpoint": ("endpoint_checkpoint", "endpoint_metadata", "fit-endpoint", 64),
    "seeded_untrained": ("seeded_checkpoint", "seeded_metadata", "seeded-untrained", 0),
}


class EvaluationError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise EvaluationError(f"not a regular file: {path}")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise EvaluationError("input binding fields changed")
    path = Path(str(value["path"]))
    if (
        not path.is_absolute()
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != value["bytes"]
        or sha256(path) != value["sha256"]
    ):
        raise EvaluationError(f"bound input changed: {path}")
    return path


def same_binding(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def stat_identity(path: Path) -> dict[str, Any]:
    value = path.lstat()
    if path.is_symlink() or not path.is_file():
        raise EvaluationError(f"checkpoint is not a regular file: {path}")
    return {
        "path": str(path),
        "bytes": value.st_size,
        "device": value.st_dev,
        "inode": value.st_ino,
        "mtime_ns": value.st_mtime_ns,
    }


def stat_check(value: Any, accepted: Mapping[str, Any]) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise EvaluationError("checkpoint binding changed")
    path = Path(str(value["path"]))
    if stat_identity(path) != dict(accepted):
        raise EvaluationError("checkpoint stat identity changed")
    if value["bytes"] != accepted["bytes"]:
        raise EvaluationError("checkpoint byte count changed")
    return path


def write(path: Path, value: Any) -> dict[str, Any]:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return binding(path)


def append(path: Path, value: Any) -> None:
    with path.open("a") as stream:
        stream.write(
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise EvaluationError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _false(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise EvaluationError(f"{label} flags changed")


def validate_config(
    config: Mapping[str, Any], path: Path, claimed: str
) -> dict[str, Any]:
    required = {
        "schema",
        "worker_id",
        "seed",
        "helpers",
        "data",
        "fit_data",
        "fit_acceptance",
        "fit_result",
        "fit_physical_closure",
        "checkpoint_inventory",
        "checkpoint_stat_identities",
        "initialized_checkpoint",
        "initialized_metadata",
        "endpoint_checkpoint",
        "endpoint_metadata",
        "seeded_checkpoint",
        "seeded_metadata",
        "plan",
        "plan_record",
        "code",
        "manifest",
        "cuda",
        "lock",
        "output_root",
        "timeout_seconds",
        "inner_timeout_seconds",
        "models",
        "dimensions",
        "parity",
        "tensor_budget",
        "flags",
    }
    if (
        set(config) != required
        or config.get("schema") != CONFIG_SCHEMA
        or sha256(path) != claimed
    ):
        raise EvaluationError("config contract or SHA changed")
    if (
        config.get("worker_id") != "gh200"
        or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("dimensions") != DIMENSIONS
        or config.get("flags") != FLAGS
    ):
        raise EvaluationError("fixed evaluation contract changed")
    if config.get("models") != {
        "source": {
            "alias": "qwen3",
            "artifact_manifest_sha256": "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553",
            "execution_dtype": "float32",
            "identity": "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554",
            "load_dtype": "float16",
        },
        "target": {
            "alias": "granite",
            "artifact_manifest_sha256": "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a",
            "execution_dtype": "float32",
            "identity": "ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b",
            "load_dtype": "bfloat16",
        },
    }:
        raise EvaluationError("model identities changed")
    if set(config.get("helpers", {})) != set(HELPER_ORDER) or set(
        config.get("code", {})
    ) != {"driver", "launcher", "comparator", "postprocessor"}:
        raise EvaluationError("code inventory changed")
    for item in [
        *config["helpers"].values(),
        *config["code"].values(),
        config["data"],
        config["fit_data"],
        config["fit_acceptance"],
        config["fit_result"],
        config["fit_physical_closure"],
        config["checkpoint_inventory"],
        config["checkpoint_stat_identities"],
        config["initialized_metadata"],
        config["endpoint_metadata"],
        config["seeded_metadata"],
        config["plan"],
        config["plan_record"],
        config["manifest"],
    ]:
        check(item)
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise EvaluationError("active driver is not bound")
    if (
        config["plan"]["sha256"] != PLAN_SHA256
        or config["data"]["sha256"] != DATA_SHA256
    ):
        raise EvaluationError("frozen plan or data changed")
    if (
        config.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/qwen-granite-generalization-v1/attempt-v1"
    ):
        raise EvaluationError("output root changed")
    cuda = config.get("cuda")
    if cuda != {
        "device": "cuda:0",
        "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
        "external_owner_baseline": [],
        "minimum_free_bytes": 50 << 30,
        "allocator_limit_bytes": 44 << 30,
        "process_ceiling_bytes": 43 << 30,
        "minimum_host_available_bytes": 64 << 30,
        "process_rss_ceiling_bytes": 64 << 30,
        "disk_reserve_bytes": 30 << 30,
    }:
        raise EvaluationError("GH200 ownership/resource contract changed")
    if config.get("lock") != {
        "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        "device": 64769,
        "inode": 19190451,
    }:
        raise EvaluationError("lock identity changed")
    if config.get("parity") != {
        "kl_maximum": 1e-5,
        "nll_delta_maximum": 1e-4,
        "argmax_matches": 64,
    }:
        raise EvaluationError("parity contract changed")
    budget = config.get("tensor_budget")
    if budget != {
        "source_prefix_tokens": 26322,
        "source_raw_bytes": 7762673664,
        "native_raw_bytes": 805421056,
        "raw_bytes": 8568094720,
        "serialized_bytes_maximum": 9693339648,
        "new_files": 128,
        "disk_reserve_bytes": 30 << 30,
    }:
        raise EvaluationError("tensor budget changed")
    data = json.loads(check(config["data"]).read_text())
    dev = data.get("validation_cases")
    ids = data.get("validation_ids")
    if (
        not isinstance(dev, list)
        or not isinstance(ids, list)
        or len(dev) != 64
        or len(ids) != 64
    ):
        raise EvaluationError("DEV inventory changed")
    if [row.get("id") for row in dev] != ids or len(set(ids)) != 64:
        raise EvaluationError("DEV order changed")
    if [row.get("prefix_bucket") for row in dev].count("approximately-256") != 32 or [
        row.get("prefix_bucket") for row in dev
    ].count("approximately-512") != 32:
        raise EvaluationError("DEV buckets changed")
    donors = data.get("wrong_source_ids")
    evidence = data.get("wrong_source_evidence")
    if (
        not isinstance(donors, dict)
        or set(donors) != set(ids)
        or not isinstance(evidence, list)
        or len(evidence) != 64
    ):
        raise EvaluationError("wrong-source inventory changed")
    indexed = {row["id"]: row for row in dev}
    for case_id, row in zip(ids, evidence, strict=True):
        donor = donors[case_id]
        if (
            row.get("case_id") != case_id
            or row.get("donor_case_id") != donor
            or donor == case_id
            or indexed[donor]["prefix_bucket"] != indexed[case_id]["prefix_bucket"]
            or indexed[donor]["article_sha256"] == indexed[case_id]["article_sha256"]
        ):
            raise EvaluationError("wrong-source evidence changed")
    fit_data = json.loads(check(config["fit_data"]).read_text())
    fit_articles = {row["article_sha256"] for row in fit_data.get("cases", [])}
    if len(fit_articles) != 20 or fit_articles & {row["article_sha256"] for row in dev}:
        raise EvaluationError("held-out separation changed")
    acceptance = json.loads(check(config["fit_acceptance"]).read_text())
    result = json.loads(check(config["fit_result"]).read_text())
    physical = json.loads(check(config["fit_physical_closure"]).read_text())
    _false(acceptance, "fit acceptance")
    _false(result, "fit result")
    _false(physical, "fit physical closure")
    if (
        config["fit_result"]["sha256"] != FIT_RESULT_SHA256
        or config["fit_physical_closure"]["sha256"] != FIT_PHYSICAL_SHA256
        or acceptance.get("schema")
        != "qwen-granite-adapter-fit-independent-acceptance/v1"
        or acceptance.get("config_sha256") != FIT_CONFIG_SHA256
        or result.get("schema") != "qwen-granite-adapter-fit-result/v1"
        or result.get("config_sha256") != FIT_CONFIG_SHA256
        or physical.get("schema") != "qwen-granite-adapter-fit-physical-closure/v1"
        or physical.get("classification") != "FIT_IMPROVED"
        or physical.get("config", {}).get("sha256") != FIT_CONFIG_SHA256
        or not same_binding(acceptance.get("result"), config["fit_result"])
        or not same_binding(
            acceptance.get("physical_closure"), config["fit_physical_closure"]
        )
        or not same_binding(physical.get("result"), config["fit_result"])
        or acceptance.get("verdict") != "ACCEPT_VALID_BOUNDED_TRAIN_FIT"
        or acceptance.get("approved") is not True
        or acceptance.get("classification") != "FIT_IMPROVED"
        or result.get("dev_evaluation_performed") is not False
        or physical.get("verdict") != "PASS_ADAPTER_FIT_PHYSICAL_CLOSURE"
        or physical.get("historical_files_rehashed", 0) != 0
    ):
        raise EvaluationError("accepted fit lineage changed")
    stats = json.loads(check(config["checkpoint_stat_identities"]).read_text())
    stat_rows = stats.get("files")
    if (
        stats.get("schema")
        != "qwen-granite-generalization-checkpoint-stat-identities/v1"
        or stats.get("accepted_fit_physical_closure_sha256") != FIT_PHYSICAL_SHA256
        or stats.get("checkpoint_files_statted") != 3
        or stats.get("historical_files_hashed") != 0
        or stats.get("gpu_owners") != []
        or not isinstance(stat_rows, list)
        or len(stat_rows) != 3
    ):
        raise EvaluationError("checkpoint stat inventory changed")
    stat_by_path = {row.get("path"): row for row in stat_rows}
    inventory = json.loads(check(config["checkpoint_inventory"]).read_text())
    records = {row["label"]: row for row in inventory.get("records", [])}
    for label, (key, metadata_key, wanted, step) in CHECKPOINTS.items():
        meta = json.loads(check(config[metadata_key]).read_text())
        if (
            records.get(wanted) != meta
            or meta.get("checkpoint") != config[key]
            or meta.get("step") != step
        ):
            raise EvaluationError(f"{label} metadata lineage changed")
        if config[key]["path"] not in stat_by_path:
            raise EvaluationError(f"{label} checkpoint stat missing")
        stat_check(config[key], stat_by_path[config[key]["path"]])
    record = json.loads(check(config["plan_record"]).read_text())
    if (
        record.get("olmo_coverage_dev_outcomes_observed") is not False
        or record.get("plan", {}).get("sha256") != PLAN_SHA256
    ):
        raise EvaluationError("prospective plan record changed")
    resolved_stats = {
        label: stat_by_path[config[key]["path"]]
        for label, (key, *_rest) in CHECKPOINTS.items()
    }
    return {
        "cases": dev,
        "validation_ids": ids,
        "donors": donors,
        "stats": resolved_stats,
    }


def load_helpers(config: Mapping[str, Any]) -> dict[str, Any]:
    mods = {
        name: load_module(name, check(config["helpers"][name])) for name in HELPER_ORDER
    }
    selected = mods["selected_layer_training"]
    if (
        getattr(selected, "DIMENSIONS", None) != DIMENSIONS
        or tuple(selected.mapping_for("normalized_depth")) != MAPPING
    ):
        raise EvaluationError("corrected 36-to-40 mapping changed")
    if getattr(mods["fit_probe"], "DIMENSIONS", None) != DIMENSIONS:
        raise EvaluationError("fit helper dimensions changed")
    return mods


def _gpu_rows(uuid: str) -> list[dict[str, int]]:
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    rows = []
    for parts in csv.reader(raw.splitlines(), skipinitialspace=True):
        if parts and parts[0] == uuid:
            rows.append({"pid": int(parts[1]), "used_bytes": int(parts[2]) << 20})
    return rows


def required_disk_bytes(config: Mapping[str, Any], *, admission: bool) -> int:
    required = int(config["cuda"]["disk_reserve_bytes"])
    if admission:
        required += int(config["tensor_budget"]["serialized_bytes_maximum"])
    return required


def resources(config: Mapping[str, Any], *, admission: bool) -> dict[str, Any]:
    cuda = config["cuda"]
    rows = _gpu_rows(cuda["gpu_uuid"])
    allowed = set() if admission else {os.getpid()}
    if {row["pid"] for row in rows} - allowed:
        raise EvaluationError("unexpected external GH200 owner")
    if admission and rows:
        raise EvaluationError("GH200 admission baseline is not empty")
    query = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    gpu = next(
        (
            {
                "uuid": p[0],
                "free_bytes": int(p[1]) << 20,
                "total_bytes": int(p[2]) << 20,
            }
            for p in csv.reader(query.splitlines(), skipinitialspace=True)
            if p[0] == cuda["gpu_uuid"]
        ),
        None,
    )
    if gpu is None or (admission and gpu["free_bytes"] < cuda["minimum_free_bytes"]):
        raise EvaluationError("GPU capacity admission failed")

    def mem(path: str, key: str) -> int:
        for line in Path(path).read_text().splitlines():
            parts = line.split()
            if parts and parts[0] == key + ":":
                return int(parts[1]) * 1024
        raise EvaluationError("host memory evidence missing")

    host = {
        "available_bytes": mem("/proc/meminfo", "MemAvailable"),
        "process_rss_bytes": mem("/proc/self/status", "VmRSS"),
    }
    if (
        host["available_bytes"] < cuda["minimum_host_available_bytes"]
        or host["process_rss_bytes"] > cuda["process_rss_ceiling_bytes"]
    ):
        raise EvaluationError("host capacity gate failed")
    own = sum(row["used_bytes"] for row in rows if row["pid"] == os.getpid())
    if own > cuda["process_ceiling_bytes"]:
        raise EvaluationError("own GPU ceiling exceeded")
    free_disk = shutil.disk_usage(Path(config["output_root"]).parent).free
    required_disk = required_disk_bytes(config, admission=admission)
    if free_disk < required_disk:
        raise EvaluationError("disk reserve unavailable")
    return {
        "gpu": gpu,
        "host_memory": host,
        "processes": rows,
        "own_bytes": own,
        "free_disk_bytes": free_disk,
        "unix": time.time(),
    }


def resource_row(
    config: Mapping[str, Any], _guard: Any, torch: Any, stage: str
) -> dict[str, Any]:
    row = {
        "stage": stage,
        **resources(config, admission=False),
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }
    if (
        max(
            row[key]
            for key in (
                "allocated_bytes",
                "reserved_bytes",
                "peak_allocated_bytes",
                "peak_reserved_bytes",
            )
        )
        > config["cuda"]["allocator_limit_bytes"]
    ):
        raise EvaluationError("allocator ceiling exceeded")
    return row


def same_manifest_after_cpu_to_cuda(
    expected: Mapping[str, Any], observed: Mapping[str, Any]
) -> bool:
    if (
        expected.get("tensor_count") != observed.get("tensor_count")
        or expected.get("finite") is not True
        or observed.get("finite") is not True
    ):
        return False
    for left, right in zip(
        expected.get("tensors", []), observed.get("tensors", []), strict=True
    ):
        if left.get("device") not in {"cpu", "cuda"} or right.get("device") != "cuda":
            return False
        if {k: v for k, v in left.items() if k != "device"} != {
            k: v for k, v in right.items() if k != "device"
        }:
            return False
    return True


def load_adapter(
    label: str,
    config: Mapping[str, Any],
    stats: Mapping[str, Any],
    mods: Mapping[str, Any],
    torch: Any,
) -> Any:
    key, metadata_key, wanted, step = CHECKPOINTS[label]
    adapter_class = mods["selected_layer_training"].mapped_adapter_class(
        mods["mesh_adapter"].PositionAwareAdapter, "normalized_depth", torch
    )
    adapter = adapter_class(**DIMENSIONS).to(device="cpu", dtype=torch.float32)
    payload = torch.load(
        stat_check(config[key], stats[label]), map_location="cpu", weights_only=True
    )
    if (
        payload.get("label") != wanted
        or payload.get("step") != step
        or payload.get("dimensions") != DIMENSIONS
        or payload.get("mapping") != "normalized_depth"
    ):
        raise EvaluationError(f"{label} checkpoint payload changed")
    adapter.load_state_dict(payload["state_dict"], strict=True)
    adapter.to("cuda:0", dtype=torch.float32).eval().requires_grad_(False)
    meta = json.loads(check(config[metadata_key]).read_text())
    observed = mods["fit_probe"]._manifest(torch, mods["roster_runtime"], adapter)
    if not same_manifest_after_cpu_to_cuda(meta["adapter_manifest"], observed):
        raise EvaluationError(f"{label} adapter manifest changed")
    return adapter


def native_references(
    config: Mapping[str, Any],
    cases: list[Mapping[str, Any]],
    runtime: Any,
    out: Path,
    mods: Mapping[str, Any],
    torch: Any,
    resources_path: Path,
) -> dict[str, Any]:
    records, refs, total = [], {}, 0
    for index, case in enumerate(cases):
        rendered = mods["fit_probe"]._render(runtime, case, mods["mesh_rendering"])
        logits = mods["transfer_runtime"].continuation_logits(
            runtime, rendered, purpose="frozen_native_full"
        )
        proof = mods["continuation_scoring"].validate_execution(
            runtime.trace,
            len(rendered["prefix_ids"]),
            rendered["continuation_ids"],
            execution_kind="native_full",
            prefix_ids=rendered["prefix_ids"],
            model_id="granite",
            purpose="frozen_native_full",
        )
        cpu = logits.detach().float().cpu()
        if list(cpu.shape) != [1, 64, 49159] or not bool(torch.isfinite(cpu).all()):
            raise EvaluationError("native reference shape/finiteness changed")
        path = out / f"{index:02d}.pt"
        estimated = int(cpu.numel() * cpu.element_size()) + (2 << 20)
        if (
            shutil.disk_usage(out).free
            < estimated + config["tensor_budget"]["disk_reserve_bytes"]
        ):
            raise EvaluationError("native reference would consume disk reserve")
        with path.open("xb") as stream:
            torch.save(
                {
                    "schema": "qwen-granite-generalization-native-reference/v1",
                    "case_id": case["id"],
                    "article_sha256": case["article_sha256"],
                    "logits": cpu,
                    "target_ids": rendered["target_ids"],
                    "trace": list(runtime.trace),
                    "execution_proof": proof,
                },
                stream,
            )
        file = binding(path)
        total += file["bytes"]
        row = {
            "case_id": case["id"],
            "file": file,
            "target_ids_sha256": canonical(rendered["target_ids"]),
            "trace": list(runtime.trace),
            "execution_proof": proof,
            "shape": list(cpu.shape),
            "dtype": str(cpu.dtype),
        }
        records.append(row)
        refs[case["id"]] = {**row, "logits": cpu}
        append(
            resources_path,
            resource_row(
                config, mods["resource_guard"], torch, f"native-reference-{index + 1}"
            ),
        )
        del logits, cpu
        gc.collect()
        torch.cuda.empty_cache()
    manifest = write(
        out / "references.json",
        {
            "schema": "qwen-granite-generalization-native-reference-manifest/v1",
            "records": records,
            "files": 64,
            "bytes": total,
            **FLAGS,
        },
    )
    freeze = write(
        out / "NATIVE-REFERENCES-FROZEN.json",
        {
            "schema": "qwen-granite-generalization-native-references-frozen/v1",
            "manifest": manifest,
            "cases": 64,
            "bytes": total,
            "candidate_evaluation_observed": False,
            **FLAGS,
        },
    )
    return {"rows": refs, "manifest": manifest, "freeze": freeze, "bytes": total}


def normalized_row(raw: Mapping[str, Any], bucket: str) -> dict[str, Any]:
    arms = {}
    for name, item in raw["arms"].items():
        metrics = item["metrics"]
        kl = metrics["kl_native_to_arm"]
        nll = metrics["nll_delta"]
        if (
            not all(
                isinstance(x, (int, float))
                and not isinstance(x, bool)
                and math.isfinite(x)
                for x in (kl, nll)
            )
            or kl < -1e-5
        ):
            raise EvaluationError("nonfinite or negative evaluation metric")
        evidence = {k: v for k, v in item.items() if k not in {"metrics", "parity"}}
        arms[name] = {"kl": kl, "nll_delta": nll, "evidence": evidence}
    parity = raw["arms"]["native_cached"]["parity"]
    if parity.get("passed") is not True:
        raise EvaluationError("native parity failed")
    return {
        "case_id": raw["case_id"],
        "article_sha256": raw["article_sha256"],
        "bucket": bucket,
        "parity": parity,
        "arms": arms,
        **FLAGS,
    }


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    inputs = validate_config(config, config_path, claimed)
    if not output.is_dir() or any(output.iterdir()):
        raise EvaluationError("launcher must provide empty output")
    write(
        output / "RUN.json",
        {
            "schema": "qwen-granite-generalization-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "gh200",
        },
    )
    mods = load_helpers(config)
    admission = resources(config, admission=True)
    write(
        output / "admission.json",
        {"schema": "qwen-granite-generalization-admission/v1", **admission},
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise EvaluationError("CUDA environment changed")
    import torch
    import transformers  # pyright: ignore[reportMissingImports]

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.set_device(0)
    total_memory = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        config["cuda"]["allocator_limit_bytes"] / total_memory, 0
    )
    write(
        output / "runtime-controls.json",
        {
            "schema": "qwen-granite-generalization-runtime-controls/v1",
            "seed": SEED,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "deterministic_algorithms": True,
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "external_owner_baseline": [],
            **FLAGS,
        },
    )
    resources_path = output / "resources.jsonl"
    source_dir = output / "source"
    native_dir = output / "native"
    eval_dir = output / "evaluation"
    source_dir.mkdir()
    native_dir.mkdir()
    eval_dir.mkdir()
    payload = {
        "cases": inputs["cases"],
        "_fit_selection": {"ordered_union_ids": inputs["validation_ids"]},
    }
    mods["resource_guard"].resources = resources
    mods["fit_probe"].resource_row = resource_row
    captures = mods["fit_probe"].capture_sources(
        config,
        payload,
        json.loads(check(config["manifest"]).read_text()),
        source_dir,
        mods,
        torch,
        transformers,
        resources_path,
    )
    loaded = {
        case_id: mods["fit_probe"]._load_capture(captures[case_id], torch)
        for case_id in inputs["validation_ids"]
    }
    append(
        resources_path,
        resource_row(config, mods["resource_guard"], torch, "source-clean"),
    )
    runtime = mods["roster_runtime"].NativeRuntime(
        torch,
        transformers,
        mods["mesh_rendering"],
        json.loads(check(config["manifest"]).read_text()),
        "granite",
        "cuda:0",
    )
    runtime.geometry = mods["mesh_architectures"].geometry(runtime.model)
    mods["roster_runtime"]._validate_execution_domain(torch, runtime.model)
    model_before = write(
        output / "model-before.json",
        mods["fit_probe"]._manifest(torch, mods["roster_runtime"], runtime.model),
    )
    append(
        resources_path,
        resource_row(config, mods["resource_guard"], torch, "target-model-loaded"),
    )
    refs = native_references(
        config, inputs["cases"], runtime, native_dir, mods, torch, resources_path
    )
    append(
        resources_path,
        resource_row(config, mods["resource_guard"], torch, "native-references-frozen"),
    )
    checkpoint_before = {
        label: stat_identity(Path(config[key]["path"]))
        for label, (key, *_rest) in CHECKPOINTS.items()
    }
    untrained = load_adapter("seeded_untrained", config, inputs["stats"], mods, torch)
    untrained_before_value = mods["fit_probe"]._manifest(
        torch, mods["roster_runtime"], untrained
    )
    untrained_before = write(
        eval_dir / "seeded-untrained-adapter-before.json", untrained_before_value
    )
    evaluations = {}
    for label in LABELS:
        adapter = load_adapter(label, config, inputs["stats"], mods, torch)
        before = write(
            eval_dir / f"{label}-adapter-before.json",
            mods["fit_probe"]._manifest(torch, mods["roster_runtime"], adapter),
        )
        if label == "initialized_start":
            write(
                output / "BASELINE-FROZEN.json",
                {
                    "schema": "qwen-granite-generalization-baseline-frozen/v1",
                    "checkpoint_stat_identity": checkpoint_before[label],
                    "adapter_manifest": before,
                    "native_references": refs["manifest"],
                    "candidate_evaluation_observed": False,
                    **FLAGS,
                },
            )
        path = eval_dir / f"{label}-measurements.jsonl"
        rows = []
        started = time.perf_counter()
        for index, case in enumerate(inputs["cases"]):
            raw = mods["fit_probe"]._measure(
                runtime,
                case,
                payload,
                captures,
                loaded,
                refs["rows"],
                adapter,
                untrained,
                inputs["donors"][case["id"]],
                config,
                mods,
                torch,
            )
            row = normalized_row(raw, case["prefix_bucket"])
            append(path, row)
            rows.append(row)
            append(
                resources_path,
                resource_row(
                    config, mods["resource_guard"], torch, f"case-{label}-{index + 1}"
                ),
            )
            gc.collect()
            torch.cuda.empty_cache()
        after_manifest = mods["fit_probe"]._manifest(
            torch, mods["roster_runtime"], adapter
        )
        after = write(eval_dir / f"{label}-adapter-after.json", after_manifest)
        if json.loads(Path(before["path"]).read_text()) != after_manifest:
            raise EvaluationError("candidate adapter mutated")
        evaluations[label] = {
            "label": label,
            "rows": 64,
            "measurements": binding(path),
            "adapter_before": before,
            "adapter_after": after,
            "adapter_frozen": True,
            "evaluation_seconds": time.perf_counter() - started,
            "case_ids": inputs["validation_ids"],
            **FLAGS,
        }
        adapter.to("cpu")
        del adapter
        gc.collect()
        torch.cuda.empty_cache()
        append(
            resources_path,
            resource_row(
                config, mods["resource_guard"], torch, f"candidate-{label}-complete"
            ),
        )
    model_after_value = mods["fit_probe"]._manifest(
        torch, mods["roster_runtime"], runtime.model
    )
    if json.loads(Path(model_before["path"]).read_text()) != model_after_value:
        raise EvaluationError("target model changed")
    model_after = write(output / "model-after.json", model_after_value)
    untrained_after_value = mods["fit_probe"]._manifest(
        torch, mods["roster_runtime"], untrained
    )
    untrained_after = write(
        eval_dir / "seeded-untrained-adapter-after.json", untrained_after_value
    )
    if untrained_after_value != untrained_before_value:
        raise EvaluationError("seeded-untrained control adapter mutated")
    untrained.to("cpu")
    del untrained
    loaded.clear()
    gc.collect()
    cleanup = mods["fit_probe"]._cleanup(
        torch, mods["roster_runtime"], runtime, output / "cleanup.json"
    )
    checkpoint_after = {
        label: stat_identity(Path(config[key]["path"]))
        for label, (key, *_rest) in CHECKPOINTS.items()
    }
    if checkpoint_after != checkpoint_before or checkpoint_before != inputs["stats"]:
        raise EvaluationError("checkpoint stat identity changed during evaluation")
    checkpoints = write(
        output / "checkpoint-identities.json",
        {
            "schema": "qwen-granite-generalization-checkpoint-identities/v1",
            "before": checkpoint_before,
            "after": checkpoint_after,
            "unchanged": True,
            **FLAGS,
        },
    )
    source_records = [
        {"case_id": case_id, "file": captures[case_id]["file"]}
        for case_id in inputs["validation_ids"]
    ]
    native_records = [
        {"case_id": row["case_id"], "file": row["file"]}
        for row in json.loads(Path(refs["manifest"]["path"]).read_text())["records"]
    ]
    inventory = write(
        output / "tensor-inventory.json",
        {
            "schema": "qwen-granite-generalization-tensor-inventory/v1",
            "source_files": 64,
            "native_files": 64,
            "files": 128,
            "records": source_records + native_records,
            "bytes": sum(r["file"]["bytes"] for r in source_records + native_records),
            **FLAGS,
        },
    )
    if (
        json.loads(Path(inventory["path"]).read_text())["bytes"]
        > config["tensor_budget"]["serialized_bytes_maximum"]
    ):
        raise EvaluationError("serialized tensor budget exceeded")
    append(
        resources_path, resource_row(config, mods["resource_guard"], torch, "completed")
    )
    result = {
        "schema": RESULT_SCHEMA,
        "config_sha256": claimed,
        "source_captures": binding(source_dir / "captures.json"),
        "native_references": refs["manifest"],
        "native_references_frozen": refs["freeze"],
        "baseline_frozen": binding(output / "BASELINE-FROZEN.json"),
        "tensor_inventory": inventory,
        "checkpoint_identities": checkpoints,
        "evaluations": evaluations,
        "seeded_untrained_control": {
            "adapter_before": untrained_before,
            "adapter_after": untrained_after,
            "adapter_frozen": True,
        },
        "resources": binding(resources_path),
        "model_before": model_before,
        "model_after": model_after,
        "cleanup": binding(output / "cleanup.json"),
        "strict_zero": cleanup["strict_zero"],
        "evaluation_rows": 128,
        "training_performed": False,
        "dev_evaluation_performed": True,
        **FLAGS,
    }
    rb = write(output / "result.json", result)
    write(
        output / "WORK-COMPLETE.json",
        {
            "schema": "qwen-granite-generalization-work-complete/v1",
            "pid": os.getpid(),
            "completed_unix": time.time(),
            "config_sha256": claimed,
            "result": rb,
            "flags": FLAGS,
        },
    )
    return result


def validate_only(config_path: Path, claimed: str) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    inputs = validate_config(config, config_path, claimed)
    mods = load_helpers(config)
    import torch

    if torch.cuda.is_initialized():
        raise EvaluationError("CPU validation initialized CUDA")
    return {
        "schema": "qwen-granite-generalization-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "gpu_started": False,
        "cases": len(inputs["cases"]),
        "mapping": list(MAPPING),
        "helpers": sorted(mods),
        **FLAGS,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.validate_only:
        print(
            json.dumps(validate_only(args.config, args.config_sha256), sort_keys=True)
        )
        return
    if args.output is None:
        parser.error("--output is required")
    try:
        execute(args.config, args.config_sha256, args.output)
    except BaseException as error:
        try:
            write(
                args.output / "FAILED.json",
                {
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "traceback": traceback.format_exc(),
                    **FLAGS,
                },
            )
        except BaseException:
            pass
        raise


if __name__ == "__main__":
    main()
