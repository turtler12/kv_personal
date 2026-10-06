"""CPU-only historical-control equivalence; never opens a tensor or uses network."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
from typing import Any

FLAGS = (
    "quality_certified",
    "qualification_allowed",
    "route_qualified",
    "winner_selected",
    "promotion_allowed",
)
PINS = {
    "proposal": "4da9de447b331cc6326f4a5bc9d9ae9434b41fdc735f781ba018f7f4776b4797",
    "proposal_review": "9e258a0f7855bdb81d3f04dd5cc1d9a399ec5104237291d6c9f42310ced60a06",
    "accepted_config": "d71406ad1ac8099de5fc335d4852149ef26c3552d85dfbe178f4113a6fae5d61",
    "accepted_result": "0e7d47aa1abd24feef48999f3e4f610d50ab08b017d1c9f15bb043fabe7b750e",
    "accepted_closure": "d213cb70e7e1fd443abcbcf1d6677796f32c83fcfb094482f17f067183c8cce8",
    "accepted_training": "a567b8c07d16e6409de5265c5605762393438e36873d478f37c8f4f8d82b4e4c",
    "endpoint_metadata": "11d52d48e30217146641272d9d7138812d8e913f654abb57792386f1bae383d5",
    "endpoint_frozen": "8615d5d799a666f633c2b8ef964bd9038db011718f809bc3e307fb6e24f79068",
    "layer_acceptance": "c415d54d284d10a5b073b676b50f55ccabeca26c225fae10f2921ae097b1b6da",
    "negative_comparison": "6c1cd2e5e5faac61d64ecee5a8cbdd08d661edc45f4f5b513db715501d88332b",
}
SCHEDULE = "c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32"
DIMENSIONS = dict(
    source_layers=36,
    source_width=2048,
    target_layers=40,
    target_width=2048,
    rank=256,
    residual_rank=64,
)
DIRECT = [
    0,
    4,
    7,
    7,
    8,
    9,
    9,
    9,
    9,
    9,
    12,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    30,
    35,
]
OPTIMIZER = dict(
    name="AdamW",
    lr=1e-5,
    betas=[0.9, 0.999],
    eps=1e-6,
    weight_decay=0.01,
    clip_norm=1.0,
    foreach=False,
)
HERE = Path(__file__).absolute().parent
SELF = HERE / "validate_equivalence.py"
TEST = HERE / "test_validate_equivalence.py"
REVIEW_SCHEMA = "qwen-granite-direct-map-equivalence-code-review/v1"
ARTIFACT_NAMES = {
    "proposal",
    "proposal_review",
    "accepted_config",
    "accepted_result",
    "accepted_closure",
    "accepted_training",
    "endpoint_metadata",
    "endpoint_frozen",
    "control_summary",
    "optimizer_first",
    "optimizer_final",
    "historical_stats",
    "runtime_controls",
    "starting_metadata",
    "training_data",
    "historical_prospective",
    "training_driver",
    "layer_acceptance",
    "layer_result",
    "layer_mapping",
    "negative_comparison",
    *{
        "helper_" + x
        for x in (
            "continuation_scoring",
            "feasibility_phase",
            "fit_probe",
            "mesh_adapter",
            "mesh_architectures",
            "mesh_rendering",
            "objective_switch",
            "resource_guard",
            "roster_runtime",
            "selected_layer_training",
            "train_core",
            "transfer_runtime",
        )
    },
}


class EquivalenceError(ValueError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise EquivalenceError(message)


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def file_identity(s: os.stat_result) -> tuple:
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def read_metadata(path: Path, root: Path, snapshots: dict | None = None) -> bytes:
    """Exact regular local metadata/code only; symlinks and tensors fail before open."""
    require(
        path.is_absolute() and path.suffix in {".json", ".py", ".md"},
        "only absolute metadata/code paths are permitted",
    )
    require(path.is_relative_to(root), "metadata path outside campaign")
    for part in [path, *path.parents]:
        require(not part.is_symlink(), "symlink metadata path")
    before = path.lstat()
    require(
        stat.S_ISREG(before.st_mode) and before.st_size <= 64 << 20,
        "metadata file type/size rejected",
    )
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
        require(
            file_identity(os.fstat(stream.fileno())) == file_identity(before),
            "metadata replaced",
        )
        data = stream.read((64 << 20) + 1)
        require(
            file_identity(os.fstat(stream.fileno())) == file_identity(before),
            "metadata changed",
        )
    require(
        file_identity(path.lstat()) == file_identity(before)
        and len(data) == before.st_size,
        "metadata changed after read",
    )
    if snapshots is not None:
        require(
            path not in snapshots or snapshots[path] == file_identity(before),
            "input snapshot changed",
        )
        snapshots[path] = file_identity(before)
    return data


def same_binding(a: dict, b: dict) -> bool:
    return a["sha256"] == b["sha256"] and a["bytes"] == b["bytes"]


def validate_contract(p: dict, docs: dict) -> dict:
    """Validate decoded contracts after the caller binds every artifact byte."""
    c, r, cl, a = (
        docs[x]
        for x in (
            "accepted_config",
            "accepted_result",
            "accepted_closure",
            "accepted_training",
        )
    )
    e, frozen, summary = (
        docs[x] for x in ("endpoint_metadata", "endpoint_frozen", "control_summary")
    )
    artifacts = p["artifacts"]
    require(set(artifacts) == ARTIFACT_NAMES, "artifact inventory changed")
    require(
        p["schema"] == "qwen-granite-direct-map-quality-prospective-inputs/v1",
        "prospective schema changed",
    )
    require(all(p.get(k) is False for k in FLAGS), "qualification flags changed")
    require(
        p.get("cpu_only") is True
        and p.get("historical_control_retraining_allowed") is False
        and p.get("new_training_arms") == ["direct_primary_monotone"],
        "new work scope changed",
    )
    for name, digest in PINS.items():
        require(artifacts[name]["sha256"] == digest, f"accepted {name} pin changed")
    for name, key in (
        ("accepted_config", "config"),
        ("accepted_result", "result"),
        ("accepted_closure", "physical_closure"),
    ):
        require(same_binding(artifacts[name], a[key]), f"acceptance {key} link changed")
    require(
        a["approved"] is True
        and a["child_exit_code"] == 0
        and a["child_reaped"] is True,
        "historical training not accepted/complete",
    )
    require(
        r["config_sha256"] == artifacts["accepted_config"]["sha256"]
        and same_binding(cl["result"], artifacts["accepted_result"]),
        "result/closure link changed",
    )
    for name, key in (
        ("endpoint_metadata", "endpoint"),
        ("endpoint_frozen", "endpoint_frozen"),
        ("control_summary", "summary"),
        ("optimizer_first", "optimizer_state_after_first_update"),
        ("optimizer_final", "optimizer_state_final"),
        ("historical_stats", "historical_checkpoint_identities"),
    ):
        require(
            same_binding(artifacts[name], r["arms"]["pure_kl_control"][key]),
            f"control {key} link changed",
        )
    require(
        same_binding(artifacts["endpoint_metadata"], frozen["endpoint"]),
        "endpoint freeze link changed",
    )
    require(
        e["checkpoint"]
        == p["historical_control"]
        == cl["endpoints"]["pure_kl_control"]
        == a["endpoint_bindings"]["pure_kl_control"],
        "historical endpoint changed",
    )
    require(
        p["common_start"]
        == c["starting_checkpoint"]
        == docs["starting_metadata"]["checkpoint"],
        "common starting checkpoint changed",
    )
    require(
        p["historical_control_stat"] == cl["endpoint_stats"]["pure_kl_control"]
        and p["common_start_stat"] == cl["starting_checkpoint_stat"],
        "historical stat lineage changed",
    )
    hs = docs["historical_stats"]
    require(
        hs["starting"]["before"] == hs["starting"]["after"] == p["common_start_stat"],
        "historical start changed during training",
    )
    require(
        e["mapping"] == "normalized_depth" and e["seed"] == c["seed"] == 2026100222,
        "historical mapping/seed changed",
    )
    require(
        p["dimensions"] == c["dimensions"] == e["dimensions"] == DIMENSIONS,
        "architecture changed",
    )
    require(p["models"] == c["models"], "model/precision identity changed")
    require(p["historical_helpers"] == c["helpers"], "helper identities changed")
    for name, binding in c["helpers"].items():
        require(
            same_binding(binding, artifacts["helper_" + name]),
            f"helper {name} byte binding changed",
        )
    require(
        same_binding(c["code"]["driver"], artifacts["training_driver"]),
        "training driver changed",
    )
    for name, key in (
        ("starting_metadata", "starting_checkpoint_metadata"),
        ("training_data", "data"),
        ("historical_prospective", "prospective_inputs"),
    ):
        require(
            same_binding(c[key], artifacts[name]), f"training {key} binding changed"
        )
    for obj in (p, c["training"], e, summary, a, r):
        require(
            obj["prior_updates"] == 2496 and obj["cumulative_updates"] == 3456,
            "prior/cumulative update counts changed",
        )
    require(
        p["added_updates"]
        == e["added_updates"]
        == c["training"]["added_updates"]
        == 960,
        "adaptation budget changed",
    )
    require(
        e["optimizer_steps"] == summary["updates"] == a["updates_per_arm"] == 960,
        "optimizer steps changed",
    )
    require(
        e["fresh_optimizer"] is True
        and e["optimizer_state_resumed"] is False
        and c["training"]["fresh_optimizer"] is True
        and c["training"]["optimizer_state_resumed"] is False,
        "optimizer restart changed",
    )
    require(
        c["training"]["objectives"]["pure_kl_control"] == "pure_kl"
        and summary["objective"] == e["objective"] == "pure_kl_control",
        "objective changed",
    )
    fixed = p["fixed_training"]
    require(
        fixed == docs["historical_prospective"]["fixed_training"],
        "training contract changed",
    )
    require(
        fixed["optimizer"] == OPTIMIZER
        and fixed["objective"] == "pure_kl"
        and fixed["mapping"] == "normalized_depth"
        and fixed["runtime_seed"] == 2026100222
        and fixed["updates"] == fixed["cases"] == 960
        and fixed["epochs"] == 1
        and fixed["scored_tokens"] == c["training"]["scored_tokens"] == 64,
        "fixed training settings changed",
    )
    order = docs["training_data"]["training_order"]
    require(
        len(order) == len({x["case_id"] for x in order}) == 960
        and canonical(order)
        == p["schedule_sha256"]
        == summary["schedule_sha256"]
        == SCHEDULE,
        "TRAIN960 order changed",
    )
    group = {k: v for k, v in OPTIMIZER.items() if k not in ("name", "clip_norm")}
    for name, step in (("optimizer_first", 1), ("optimizer_final", 960)):
        opt = docs[name]
        require(
            opt["group"] == group
            and opt["expected_step"] == step
            and opt["parameters"] == 9
            and len(opt["rows"]) == 9
            and all(x["step"] == step for x in opt["rows"]),
            "optimizer evidence changed",
        )
    runtime = docs["runtime_controls"]
    require(
        runtime["seed"] == 2026100222
        and runtime["deterministic_algorithms"] is True
        and runtime["matmul_allow_tf32"] is False
        and runtime["cudnn_allow_tf32"] is False
        and runtime["cublas_workspace_config"] == ":4096:8",
        "runtime precision/seed changed",
    )
    require(
        same_binding(
            artifacts["runtime_controls"], cl["files"]["run-v1/runtime-controls.json"]
        ),
        "runtime evidence link changed",
    )
    la, lr, lm = (
        docs[x] for x in ("layer_acceptance", "layer_result", "layer_mapping")
    )
    require(
        la["verdict"] == "ACCEPT_VALID_DIRECT_LAYER_DIAGNOSTIC_METADATA"
        and same_binding(la["result"], artifacts["layer_result"])
        and same_binding(la["frozen_mappings"], artifacts["layer_mapping"])
        and lr["frozen_mappings_sha256"] == artifacts["layer_mapping"]["sha256"],
        "accepted direct mapping links changed",
    )
    require(
        p["maps"]["direct_primary_monotone"]
        == lm["mappings"]["primary_monotone"]["source_by_target"]
        == DIRECT
        and p["maps"]["normalized_depth"] == [round(i * 35 / 39) for i in range(40)]
        and p["maps"]["source_layer_zero_anchor"] == 0,
        "layer mapping or source-zero anchor changed",
    )
    return {
        "verdict": "PASS_METADATA_CODE_EQUIVALENCE",
        "artifacts_verified": len(artifacts),
        "historical_tensor_files_opened": 0,
        "historical_tensor_hashes": 0,
        "network_used": False,
        "gpu_used": False,
        "control_retraining_required": False,
        "current_remote_stat_verification_pending": True,
        "new_direct_map_updates": 960,
        **dict.fromkeys(FLAGS, False),
    }


def revalidate(snapshots: dict) -> None:
    for path, identity in snapshots.items():
        require(
            stat.S_ISREG(path.lstat().st_mode)
            and file_identity(path.lstat()) == identity,
            "input changed after snapshot: " + str(path),
        )


def validate(inputs: Path, root: Path, snapshots: dict | None = None) -> dict:
    snapshots = {} if snapshots is None else snapshots
    payload = read_metadata(inputs, root, snapshots)
    p = json.loads(payload)
    require(set(p["artifacts"]) == ARTIFACT_NAMES, "artifact inventory changed")
    docs = {}
    for name, binding in p["artifacts"].items():
        data = read_metadata(Path(binding["path"]), root, snapshots)
        require(
            len(data) == binding["bytes"]
            and hashlib.sha256(data).hexdigest() == binding["sha256"],
            f"{name} content binding changed",
        )
        if Path(binding["path"]).suffix == ".json":
            docs[name] = json.loads(data)
    result = validate_contract(p, docs)
    result["inputs_sha256"] = hashlib.sha256(payload).hexdigest()
    revalidate(snapshots)
    return result


def metadata_binding(path: Path, raw: bytes) -> dict:
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def publish(inputs: Path, root: Path, review: Path, output: Path) -> dict:
    snapshots: dict = {}
    lineage = {}
    for name, path in (("validator", SELF), ("test", TEST), ("review", review)):
        raw = read_metadata(path, root, snapshots)
        lineage[name] = metadata_binding(path, raw)
    reviewed = json.loads(read_metadata(review, root, snapshots))
    require(
        set(reviewed) == {"schema", "verdict", "approved", "files", *FLAGS}
        and reviewed["schema"] == REVIEW_SCHEMA
        and reviewed["approved"] is True
        and reviewed["verdict"] == "APPROVE_METADATA_CODE_EQUIVALENCE_PREFLIGHT"
        and all(reviewed.get(k) is False for k in FLAGS)
        and reviewed["files"] == {k: lineage[k] for k in ("validator", "test")},
        "independent code review changed",
    )
    result = validate(inputs, root, snapshots)
    result["code_lineage"] = lineage
    result["inputs"] = metadata_binding(inputs, read_metadata(inputs, root, snapshots))
    revalidate(snapshots)
    require(
        output.suffix == ".json" and output.parent == HERE,
        "output must be new local preflight JSON",
    )
    payload = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    descriptor, temp_name = tempfile.mkstemp(prefix=".equivalence-", dir=HERE)
    temporary = Path(temp_name)
    published_identity = None
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        revalidate(snapshots)
        os.link(
            temporary, output
        )  # Exclusive publication; never replace existing evidence.
        published_identity = file_identity(temporary.lstat())
        revalidate(snapshots)
        require(
            file_identity(output.lstat()) == published_identity
            and read_metadata(output, root) == payload,
            "published preflight changed",
        )
    except BaseException:
        if (
            published_identity is not None
            and output.exists()
            and file_identity(output.lstat()) == published_identity
        ):
            output.unlink()
        raise
    finally:
        temporary.unlink(missing_ok=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    result = publish(
        args.inputs.absolute(),
        args.campaign_root.absolute(),
        args.review.absolute(),
        args.output.absolute(),
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
