"""Evaluation-only endpoint-04096 replay over the frozen original TRAIN64."""

from __future__ import annotations
import argparse
import gc
import hashlib
import importlib.util
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping

CONFIG_SCHEMA = "olmo-granite-extension-train-replay-config/v1"
RESULT_SCHEMA = "olmo-granite-extension-train-replay-result/v1"
PLAN_SHA256 = "b065ae602675ab008355a5c81d6671b2642dfa81fb0ee5c47b1a583a13472281"
INPUTS_SHA256 = "ef66268bfe349ad24782b7cd0f60a1d39f402008e830afe490316f3f9b6e286d"
ANCHORS_SHA256 = "3fb2c32a20d668dd4d37fca1842aac1de2675ac0c5d3d474ae5ca184d04bd87b"
SEED = 2026100222
TIMEOUT = 1800
INNER_TIMEOUT = 1680
FLAGS = {
    k: False
    for k in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
REMOTE_ROOT = (
    "/home/ubuntu/model-mesh-20260926/olmo-granite-extension-train-replay-import-retry-v1/attempt-v1"
)
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "prior_replay_driver",
    "prior_replay_config",
    "prior_acceptance",
    "prior_result",
    "prior_physical",
    "extension_evaluation_driver",
    "extension_evaluation_config",
    "extension_training_acceptance",
    "extension_training_result",
    "extension_training_physical",
    "extension_evaluation_acceptance",
    "prospective_inputs",
    "native_manifest",
    "tensor_stat_anchors",
    "manifest",
    "plan",
    "plan_approval",
    "code",
    "cuda",
    "lock",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "flags",
}


class ReplayError(RuntimeError):
    pass


def prior_canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(v: Any) -> Path:
    if not isinstance(v, Mapping) or set(v) != {"path", "bytes", "sha256"}:
        raise ReplayError("binding changed")
    p = Path(str(v["path"]))
    if (
        not p.is_absolute()
        or not p.is_file()
        or p.is_symlink()
        or p.stat().st_size != v["bytes"]
        or sha256(p) != v["sha256"]
    ):
        raise ReplayError("bound input changed: " + str(p))
    return p


def stat_identity(p: Path) -> dict[str, Any]:
    s = p.stat()
    return {
        "path": str(p),
        "bytes": s.st_size,
        "device": s.st_dev,
        "inode": s.st_ino,
        "mtime_ns": s.st_mtime_ns,
    }


def stat_check(v: Any) -> Path:
    if not isinstance(v, Mapping) or set(v) != {"path", "bytes", "sha256"}:
        raise ReplayError("tensor binding changed")
    p = Path(str(v["path"]))
    if (
        not p.is_absolute()
        or not p.is_file()
        or p.is_symlink()
        or p.stat().st_size != v["bytes"]
    ):
        raise ReplayError("tensor stat changed")
    return p


def load(name: str, p: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, p)
    if spec is None or spec.loader is None:
        raise ReplayError("module unavailable")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def same(a: Any, b: Any) -> bool:
    return (
        isinstance(a, Mapping)
        and a.get("bytes") == b.get("bytes")
        and a.get("sha256") == b.get("sha256")
    )


def false(v: Mapping[str, Any]) -> None:
    if any(v.get(k) is not x for k, x in FLAGS.items()):
        raise ReplayError("qualification flags changed")


def validate_config(
    config: Mapping[str, Any], path: Path, claimed: str
) -> dict[str, Any]:
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or sha256(path) != claimed
    ):
        raise ReplayError("config changed")
    if (
        config.get("worker_id") != "h100"
        or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("output_root") != REMOTE_ROOT
        or config.get("flags") != FLAGS
    ):
        raise ReplayError("fixed contract changed")
    if set(config.get("code", {})) != {
        "driver",
        "launcher",
        "collector",
        "postprocessor",
    }:
        raise ReplayError("code inventory changed")
    for v in [
        config[k]
        for k in TOP_KEYS
        - {
            "schema",
            "worker_id",
            "seed",
            "cuda",
            "lock",
            "output_root",
            "timeout_seconds",
            "inner_timeout_seconds",
            "flags",
        }
        if k not in {"code"}
    ] + list(config["code"].values()):
        check(v)
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise ReplayError("active driver not bound")
    prior = load("frozen_prior_train_replay", check(config["prior_replay_driver"]))
    pcp = check(config["prior_replay_config"])
    pc = json.loads(pcp.read_text())
    pv = prior.validate_config(pc, pcp, config["prior_replay_config"]["sha256"])
    if config["cuda"] != pc["cuda"] or config["lock"] != pc["lock"]:
        raise ReplayError("resource contract changed")
    ext = load("frozen_extension_eval", check(config["extension_evaluation_driver"]))
    ecp = check(config["extension_evaluation_config"])
    ec = json.loads(ecp.read_text())
    ext.validate_config(ec, ecp, config["extension_evaluation_config"]["sha256"])
    pa = json.loads(check(config["prior_acceptance"]).read_text())
    pr = json.loads(check(config["prior_result"]).read_text())
    pp = json.loads(check(config["prior_physical"]).read_text())
    if (
        pa.get("schema") != "olmo-granite-train-replay-independent-acceptance/v1"
        or pa.get("verdict") != "ACCEPT_VALID_TRAIN_REPLAY"
        or pa.get("approved") is not True
        or not same(pa.get("result"), config["prior_result"])
        or not same(pa.get("physical_closure"), config["prior_physical"])
        or pp.get("verdict") != "PASS_TRAIN_REPLAY_PHYSICAL_CLOSURE"
        or not same(pp.get("result"), config["prior_result"])
    ):
        raise ReplayError("prior replay not accepted")
    for v in (pa, pr, pp):
        false(v)
    ta = json.loads(check(config["extension_training_acceptance"]).read_text())
    tr = json.loads(check(config["extension_training_result"]).read_text())
    tp = json.loads(check(config["extension_training_physical"]).read_text())
    ea = json.loads(check(config["extension_evaluation_acceptance"]).read_text())
    if (
        ta.get("schema")
        != "olmo-granite-coverage-extension-training-independent-acceptance/v1"
        or ta.get("verdict") != "ACCEPT_VALID_COVERAGE_EXTENSION_TRAINING_PHASE"
        or ta.get("approved") is not True
        or not same(ta.get("result"), config["extension_training_result"])
        or not same(ta.get("physical_closure"), config["extension_training_physical"])
        or tr.get("cumulative_updates") != 4096
        or tp.get("endpoint") != ec["extended_endpoint_checkpoint"]
        or tp.get("endpoint_stat") is None
        or tp.get("schema")
        != "olmo-granite-coverage-extension-training-physical-closure/v1"
        or tp.get("verdict") != "PASS_COVERAGE_EXTENSION_TRAINING_PHYSICAL_CLOSURE"
        or ea.get("schema")
        != "olmo-granite-coverage-extension-evaluation-independent-acceptance/v1"
        or ea.get("verdict") != "ACCEPT_VALID_COVERAGE_EXTENSION_EVALUATION_PHASE"
        or ea.get("config_sha256") != config["extension_evaluation_config"]["sha256"]
        or ea.get("approved") is not True
    ):
        raise ReplayError("extension endpoint not accepted")
    for v in (ta, tr, tp, ea):
        false(v)
    approval = json.loads(check(config["plan_approval"]).read_text())
    pros = json.loads(check(config["prospective_inputs"]).read_text())
    if (
        approval
        != {
            "schema": "olmo-granite-extension-train-replay-plan-approval/v1",
            "verdict": "APPROVE_FIXED_EXTENSION_TRAIN_REPLAY",
            "approved": True,
            "plan_sha256": PLAN_SHA256,
            "prospective_inputs_sha256": INPUTS_SHA256,
            **FLAGS,
        }
        or config["plan"]["sha256"] != PLAN_SHA256
        or config["prospective_inputs"]["sha256"] != INPUTS_SHA256
        or config["tensor_stat_anchors"]["sha256"] != ANCHORS_SHA256
        or pros.get("schema")
        != "olmo-granite-extension-train-replay-prospective-inputs/v1"
    ):
        raise ReplayError("plan/input approval missing")
    false(approval)
    expected_inputs = {
        "prior_acceptance": config["prior_acceptance"],
        "prior_result": config["prior_result"],
        "prior_physical": config["prior_physical"],
        "prior_selection": pc["selection"],
        "extension_training_acceptance": config["extension_training_acceptance"],
        "extension_training_physical": config["extension_training_physical"],
        "extension_evaluation_acceptance": config["extension_evaluation_acceptance"],
    }
    if any(
        not same(pros.get("inputs", {}).get(name), binding)
        for name, binding in expected_inputs.items()
    ):
        raise ReplayError("prospective input crosslink changed")
    nm = json.loads(check(config["native_manifest"]).read_text())
    anchors = json.loads(check(config["tensor_stat_anchors"]).read_text())
    records = nm.get("records")
    if (
        not isinstance(records, list)
        or len(records) != 64
        or [r["case_id"] for r in records] != [c["id"] for c in pv["inputs"]["dev"]]
        or anchors.get("schema")
        != "olmo-granite-extension-train-replay-stat-anchors/v1"
        or anchors.get("historical_tensor_files_rehashed") != 0
        or len(anchors.get("native_references", [])) != 64
        or anchors.get("sources") != pp.get("source_stat_identities")
        or len(anchors.get("checkpoints", [])) != 2
        or anchors["checkpoints"][0] != tp["endpoint_stat"]
    ):
        raise ReplayError("stat anchors changed")
    return {
        "prior": prior,
        "prior_config": pc,
        "base": pv["base"],
        "base_config": pv["base_config"],
        "extension": ext,
        "extension_config": ec,
        "inputs": pv["inputs"],
        "manifest": nm,
        "native_stats": anchors["native_references"],
        "source_stats": anchors["sources"],
        "checkpoint_stats": anchors["checkpoints"],
    }


def snapshot_identities(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        p = stat_check(
            {
                "path": row["path"],
                "bytes": row["bytes"],
                "sha256": row.get("sha256", "0" * 64),
            }
        )
        observed = stat_identity(p)
        if observed != {
            k: row[k] for k in ("path", "bytes", "device", "inode", "mtime_ns")
        }:
            raise ReplayError("historical tensor identity changed")
        out.append(observed)
    return out


def load_references(v: Mapping[str, Any], torch: Any) -> dict[str, Any]:
    refs = {}
    cases = {c["id"]: c for c in v["inputs"]["dev"]}
    for row, anchor in zip(v["manifest"]["records"], v["native_stats"], strict=True):
        p = stat_check(row["file"])
        if stat_identity(p) != anchor:
            raise ReplayError("native reference stat changed")
        x = torch.load(p, map_location="cpu", weights_only=True)
        logits = x.get("logits")
        case = cases[row["case_id"]]
        if (
            x.get("schema") != "olmo-granite-train-replay-native-reference/v1"
            or x.get("case_id") != row["case_id"]
            or x.get("article_sha256") != case["article_sha256"]
            or prior_canonical(x.get("target_ids")) != row["target_ids_sha256"]
            or x.get("trace") != row["trace"]
            or x.get("execution_proof") != row["execution_proof"]
            or list(getattr(logits, "shape", ())) != [1, 64, 49159]
            or str(getattr(logits, "dtype", None)) != "torch.float32"
            or not bool(torch.isfinite(logits).all())
        ):
            raise ReplayError("native reference payload changed")
        refs[row["case_id"]] = {
            "file": row["file"],
            "logits": logits,
            "target_ids_sha256": row["target_ids_sha256"],
            "trace": row["trace"],
            "execution_proof": row["execution_proof"],
            "shape": row["shape"],
            "dtype": row["dtype"],
        }
    return refs


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    c = json.loads(config_path.read_text())
    v = validate_config(c, config_path, claimed)
    prior = v["prior"]
    base = v["base"]
    base_config = v["base_config"]
    ext = v["extension"]
    ec = v["extension_config"]
    inputs = v["inputs"]
    prior.prepare_output(output)
    run = output
    prior.write(
        run / "RUN.json",
        {
            "schema": "olmo-granite-extension-train-replay-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "h100",
        },
    )
    mods = base.load_helpers(base_config)
    guard = mods["resource_guard"]
    prior.write(
        run / "admission.json",
        {
            "schema": "olmo-granite-extension-train-replay-admission/v1",
            **guard.resources(dict(base_config), admission=True),
        },
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != c["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise ReplayError("CUDA environment changed")
    import torch
    import transformers

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(
        c["cuda"]["allocator_limit_bytes"]
        / torch.cuda.get_device_properties(0).total_memory,
        0,
    )
    prior.write(
        run / "runtime-controls.json",
        {
            "schema": "olmo-granite-extension-train-replay-runtime-controls/v1",
            "seed": SEED,
            "deterministic_algorithms": True,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            **FLAGS,
        },
    )
    resources = run / "resources.jsonl"
    replay = run / "replay"
    replay.mkdir()
    runtime = adapter = untrained = None
    primary = None
    historical_before = {
        "sources": snapshot_identities(v["source_stats"]),
        "native_references": snapshot_identities(v["native_stats"]),
        "checkpoints": snapshot_identities(v["checkpoint_stats"]),
    }
    before = {
        "extended_endpoint_checkpoint": historical_before["checkpoints"][0],
        "seeded_untrained_checkpoint": historical_before["checkpoints"][1],
    }
    if list(before.values()) != v["checkpoint_stats"]:
        raise ReplayError("checkpoint anchor changed")
    try:
        roster = mods["roster_runtime"]
        manifest = json.loads(prior.check(base_config["manifest"]).read_text())
        runtime = mods["selected_layer_training"].build_bf16_runtime(
            manifest["models"]["granite"],
            torch=torch,
            transformers=transformers,
            rendering=mods["mesh_rendering"],
            roster=roster,
        )
        roster._validate_execution_domain(torch, runtime.model)
        model_before = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        if model_before != inputs["accepted_model_manifest"]:
            raise ReplayError("model manifest changed")
        prior.write(run / "model-before.json", model_before)
        prior.append(
            resources,
            mods["fit_probe"].resource_row(
                base_config, guard, torch, "target-model-loaded"
            ),
        )
        refs = load_references(v, torch)
        prior.append(
            resources,
            mods["fit_probe"].resource_row(
                base_config, guard, torch, "native-references-loaded"
            ),
        )
        untrained = ext.load_adapter(ec, "seeded_untrained", mods, torch, roster)
        ub = mods["fit_probe"]._manifest(torch, roster, untrained)
        ubb = prior.write(replay / "seeded-untrained-before.json", ub)
        adapter = ext.load_adapter(ec, "extended_endpoint", mods, torch, roster)
        prior.append(
            resources,
            mods["fit_probe"].resource_row(
                base_config, guard, torch, "replay-extended_endpoint-loaded"
            ),
        )
        result = prior.evaluate_candidate(
            "extended_endpoint",
            adapter,
            untrained,
            runtime,
            base_config,
            inputs,
            refs,
            replay,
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
        prior.append(
            resources,
            mods["fit_probe"].resource_row(
                base_config, guard, torch, "replay-extended_endpoint-complete"
            ),
        )
        ua = mods["fit_probe"]._manifest(torch, roster, untrained)
        if ua != ub:
            raise ReplayError("seeded control changed")
        uab = prior.write(replay / "seeded-untrained-after.json", ua)
        model_after = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        if model_after != model_before:
            raise ReplayError("recipient model changed")
        prior.write(run / "model-after.json", model_after)
        prior.append(
            resources,
            mods["fit_probe"].resource_row(
                base_config, guard, torch, "completed"
            ),
        )
        untrained.to("cpu")
        untrained = None
        gc.collect()
        cleanup = mods["fit_probe"]._cleanup(
            torch, roster, runtime, run / "cleanup.json"
        )
        runtime = None
        historical_after = {
            "sources": snapshot_identities(v["source_stats"]),
            "native_references": snapshot_identities(v["native_stats"]),
            "checkpoints": snapshot_identities(v["checkpoint_stats"]),
        }
        if historical_after != historical_before:
            raise ReplayError("historical tensor identity changed")
        after = {
            "extended_endpoint_checkpoint": historical_after["checkpoints"][0],
            "seeded_untrained_checkpoint": historical_after["checkpoints"][1],
        }
        identities = prior.write(
            run / "checkpoint-identities.json",
            {
                "schema": "olmo-granite-extension-train-replay-checkpoint-identities/v1",
                "before": before,
                "after": after,
                "unchanged": True,
                **FLAGS,
            },
        )
        historical = prior.write(
            run / "historical-identities.json",
            {
                "schema": "olmo-granite-extension-train-replay-historical-identities/v1",
                "before": historical_before,
                "after": historical_after,
                "unchanged": True,
                **FLAGS,
            },
        )
        inventory = prior.write(
            run / "tensor-inventory.json",
            {
                "schema": "olmo-granite-extension-train-replay-tensor-inventory/v1",
                "new_tensor_files": 0,
                "new_tensor_bytes": 0,
                "historical_source_files": 64,
                "historical_native_reference_files": 64,
                "historical_checkpoint_files": 2,
                "historical_files_rehashed": 0,
                **FLAGS,
            },
        )
        out = {
            "schema": RESULT_SCHEMA,
            "config_sha256": claimed,
            "evaluations": {"extended_endpoint": result},
            "historical_identities": historical,
            "tensor_inventory": inventory,
            "checkpoint_identities": identities,
            "seeded_untrained_before": ubb,
            "seeded_untrained_after": uab,
            "seeded_untrained_frozen": True,
            "prior_result": c["prior_result"],
            "prior_physical": c["prior_physical"],
            "native_manifest": c["native_manifest"],
            "tensor_stat_anchors": c["tensor_stat_anchors"],
            "resources": prior.binding(resources),
            "model_before": prior.binding(run / "model-before.json"),
            "model_after": prior.binding(run / "model-after.json"),
            "cleanup": prior.binding(run / "cleanup.json"),
            "strict_zero": cleanup["strict_zero"],
            "replay_rows": 64,
            "replay_cases": 64,
            "training_performed": False,
            "train_replay_performed": True,
            "dev_evaluation_performed": False,
            "classification": "EXTENSION_TRAIN_REPLAY_COMPLETE_UNQUALIFIED",
            **FLAGS,
        }
        rb = prior.write(run / "result.json", out)
        prior.write(
            run / "WORK-COMPLETE.json",
            {
                "schema": "olmo-granite-extension-train-replay-work-complete/v1",
                "pid": os.getpid(),
                "completed_unix": time.time(),
                "config_sha256": claimed,
                "result": rb,
                "flags": FLAGS,
            },
        )
        return out
    except BaseException as e:
        primary = e
        try:
            prior.write(
                run / "primary-error.json",
                {
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                    "traceback": traceback.format_exc(),
                    **FLAGS,
                },
            )
        except BaseException:
            pass
        traceback.clear_frames(e.__traceback__)
        raise
    finally:
        for x in (adapter, untrained):
            if x is not None:
                try:
                    x.to("cpu")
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
            except BaseException as ce:
                try:
                    prior.write(
                        run / "cleanup-error.json",
                        {
                            "error_type": type(ce).__name__,
                            "error_message": str(ce),
                            "primary_error": type(primary).__name__
                            if primary
                            else None,
                            **FLAGS,
                        },
                    )
                except BaseException:
                    pass


def validate_only(p: Path, h: str) -> dict[str, Any]:
    c = json.loads(p.read_text())
    validated = validate_config(c, p, h)
    mods = sorted(validated["base"].load_helpers(validated["base_config"]))
    import torch

    if torch.cuda.is_initialized():
        raise ReplayError("CPU validation initialized CUDA")
    return {
        "schema": "olmo-granite-extension-train-replay-cpu-validation/v1",
        "config_sha256": h,
        "cpu_validation_passed": True,
        "imported_helpers": mods,
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--config-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--validate-only", action="store_true")
    a = p.parse_args()
    if a.validate_only:
        print(json.dumps(validate_only(a.config, a.config_sha256), sort_keys=True))
        return
    previous = {
        s: signal.getsignal(s)
        for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    }

    def stop(n: int, _f: Any) -> None:
        raise ReplayError(f"received signal {n}")

    for s in previous:
        signal.signal(s, stop)
    signal.setitimer(signal.ITIMER_REAL, INNER_TIMEOUT)
    try:
        execute(a.config, a.config_sha256, a.output)
    except BaseException as e:
        if a.output.is_dir() and not (a.output / "FAILED.json").exists():
            try:
                prior = load(
                    "failure_writer",
                    check(json.loads(a.config.read_text())["prior_replay_driver"]),
                )
                prior.write(
                    a.output / "FAILED.json",
                    {
                        "schema": "olmo-granite-extension-train-replay-failed/v1",
                        "error_type": type(e).__name__,
                        "error_message": str(e),
                        "traceback": traceback.format_exc(),
                        "config_sha256": a.config_sha256,
                        **FLAGS,
                    },
                )
            except BaseException:
                pass
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for s, h in previous.items():
            signal.signal(s, h)


if __name__ == "__main__":
    main()
