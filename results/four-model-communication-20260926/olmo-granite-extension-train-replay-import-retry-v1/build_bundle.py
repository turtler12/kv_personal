"""Build the metadata-only extension TRAIN replay payload."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "olmo-granite-train-replay-v1"
EXT = ROOT.parent / "olmo-granite-coverage-extension-v1"
REMOTE_ROOT = Path("/home/ubuntu/model-mesh-20260926/olmo-granite-extension-train-replay-import-retry-v1")
REMOTE = REMOTE_ROOT / "code-v1"
PRIOR_REMOTE = Path("/home/ubuntu/model-mesh-20260926/olmo-granite-train-replay-v1")
EXT_REMOTE = Path("/home/ubuntu/model-mesh-20260926/olmo-granite-coverage-extension-v1")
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


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind(path: Path, destination: Path | None = None) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or path.suffix == ".pt":
        raise ValueError("expected regular metadata/code")
    return {"path": str(destination or path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("JSON object required")
    return value


def same(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return all(left.get(key) == right.get(key) for key in ("bytes", "sha256"))


def false_flags(value: Mapping[str, Any]) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError("qualification flags changed")


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def inputs() -> dict[str, Any]:
    prospective_path = ROOT / "prospective-inputs-v1.json"
    prospective = read(prospective_path)
    if prospective.get("schema") != "olmo-granite-extension-train-replay-prospective-inputs/v1":
        raise ValueError("prospective inputs changed")
    for name, record in prospective.get("inputs", {}).items():
        path = Path(record["path"])
        if not same(record, bind(path, path)):
            raise ValueError(f"prospective input changed: {name}")

    pa_path = PRIOR / "replay-independent-acceptance-v1.json"
    pr_path = PRIOR / "retrieved-replay-v1/run-v1/result.json"
    pp_path = PRIOR / "replay-physical-closure-v1.json"
    pa, pr, pp = read(pa_path), read(pr_path), read(pp_path)
    if (
        pa.get("schema") != "olmo-granite-train-replay-independent-acceptance/v1"
        or pa.get("verdict") != "ACCEPT_VALID_TRAIN_REPLAY"
        or pa.get("approved") is not True
        or not same(pa["result"], bind(pr_path))
        or not same(pa["physical_closure"], bind(pp_path))
        or pp.get("verdict") != "PASS_TRAIN_REPLAY_PHYSICAL_CLOSURE"
    ):
        raise ValueError("prior replay not accepted")

    ta_path = EXT / "training-v1/training-independent-acceptance-v1.json"
    tr_path = EXT / "training-v1/retrieved-training-v1/run-v1/result.json"
    tp_path = EXT / "training-v1/training-physical-closure-v1.json"
    ea_path = EXT / "evaluation-v1/evaluation-independent-acceptance-v1.json"
    ta, tr, tp, ea = read(ta_path), read(tr_path), read(tp_path), read(ea_path)
    if (
        ta.get("schema") != "olmo-granite-coverage-extension-training-independent-acceptance/v1"
        or ta.get("verdict") != "ACCEPT_VALID_COVERAGE_EXTENSION_TRAINING_PHASE"
        or ta.get("approved") is not True
        or not same(ta["result"], bind(tr_path))
        or not same(ta["physical_closure"], bind(tp_path))
        or tr.get("cumulative_updates") != 4096
        or tp.get("verdict") != "PASS_COVERAGE_EXTENSION_TRAINING_PHYSICAL_CLOSURE"
        or ea.get("schema") != "olmo-granite-coverage-extension-evaluation-independent-acceptance/v1"
        or ea.get("verdict") != "ACCEPT_VALID_COVERAGE_EXTENSION_EVALUATION_PHASE"
        or ea.get("approved") is not True
    ):
        raise ValueError("extension evidence not accepted")

    approval = read(ROOT / "prospective-plan-approval-v1.json")
    expected_approval = {
        "schema": "olmo-granite-extension-train-replay-plan-approval/v1",
        "verdict": "APPROVE_FIXED_EXTENSION_TRAIN_REPLAY",
        "approved": True,
        "plan_sha256": sha256(ROOT / "PLAN.md"),
        "prospective_inputs_sha256": sha256(prospective_path),
        **FLAGS,
    }
    if approval != expected_approval:
        raise ValueError("prospective plan is not approved")

    review_path = ROOT / "code-review-v1.json"
    review = read(review_path)
    expected_review = {
        "schema": "olmo-granite-extension-train-replay-code-review/v1",
        "verdict": "APPROVE_EXTENSION_TRAIN_REPLAY_CODE",
        "approved": True,
        **FLAGS,
    }
    if any(review.get(key) != value for key, value in expected_review.items()):
        raise ValueError("code review is missing")
    for key, name in (
        ("driver", "replay_phase.py"),
        ("launcher", "launch_replay.py"),
        ("operator", "operate.py"),
        ("collector", "collector.py"),
        ("postprocessor", "evaluate_replay.py"),
        ("builder", "build_bundle.py"),
    ):
        if not same(review.get(key, {}), bind(ROOT / name)):
            raise ValueError(f"code changed after review: {name}")

    for value in (pa, pr, pp, ta, tr, tp, ea, approval, review):
        false_flags(value)
    return {
        "prior_config": read(PRIOR / "protocol-h100-v1.json"),
        "prior_acceptance": pa_path,
        "prior_result": pr_path,
        "prior_physical": pp_path,
        "training_acceptance": ta_path,
        "training_result": tr_path,
        "training_physical": tp_path,
        "evaluation_acceptance": ea_path,
        "review": review_path,
    }


def protocol(resolved: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Path]]:
    prior_config = resolved["prior_config"]
    files = {
        "replay_phase.py": ROOT / "replay_phase.py",
        "launch_replay.py": ROOT / "launch_replay.py",
        "collector.py": ROOT / "collector.py",
        "evaluate_replay.py": ROOT / "evaluate_replay.py",
        "prospective-inputs-v1.json": ROOT / "prospective-inputs-v1.json",
        "tensor-stat-anchors-v1.json": ROOT / "tensor-stat-anchors-v1.json",
        "PLAN.md": ROOT / "PLAN.md",
        "prospective-plan-approval-v1.json": ROOT / "prospective-plan-approval-v1.json",
        "code-review-v1.json": resolved["review"],
        "prior-acceptance.json": resolved["prior_acceptance"],
        "prior-result.json": resolved["prior_result"],
        "prior-physical.json": resolved["prior_physical"],
        "extension-training-acceptance.json": resolved["training_acceptance"],
        "extension-training-result.json": resolved["training_result"],
        "extension-training-physical.json": resolved["training_physical"],
        "extension-evaluation-acceptance.json": resolved["evaluation_acceptance"],
    }

    def staged(name: str) -> dict[str, Any]:
        return bind(files[name], REMOTE / name)

    config = {
        "schema": "olmo-granite-extension-train-replay-config/v1",
        "worker_id": "h100",
        "seed": 2026100222,
        "prior_replay_driver": bind(PRIOR / "replay_phase.py", PRIOR_REMOTE / "code-v1/replay_phase.py"),
        "prior_replay_config": bind(PRIOR / "protocol-h100-v1.json", PRIOR_REMOTE / "code-v1/protocol-h100-v1.json"),
        "prior_acceptance": staged("prior-acceptance.json"),
        "prior_result": staged("prior-result.json"),
        "prior_physical": staged("prior-physical.json"),
        "extension_evaluation_driver": bind(EXT / "eval_phase.py", EXT_REMOTE / "evaluation-v1/code-v1/eval_phase.py"),
        "extension_evaluation_config": bind(EXT / "evaluation-v1/protocol-h100-v1.json", EXT_REMOTE / "evaluation-v1/code-v1/protocol-h100-v1.json"),
        "extension_training_acceptance": staged("extension-training-acceptance.json"),
        "extension_training_result": staged("extension-training-result.json"),
        "extension_training_physical": staged("extension-training-physical.json"),
        "extension_evaluation_acceptance": staged("extension-evaluation-acceptance.json"),
        "prospective_inputs": staged("prospective-inputs-v1.json"),
        "native_manifest": bind(PRIOR / "retrieved-replay-v1/run-v1/native/references.json", PRIOR_REMOTE / "attempt-v1/run-v1/native/references.json"),
        "tensor_stat_anchors": staged("tensor-stat-anchors-v1.json"),
        "manifest": prior_config["manifest"],
        "plan": staged("PLAN.md"),
        "plan_approval": staged("prospective-plan-approval-v1.json"),
        "code": {
            "driver": staged("replay_phase.py"),
            "launcher": staged("launch_replay.py"),
            "collector": staged("collector.py"),
            "postprocessor": staged("evaluate_replay.py"),
        },
        "cuda": prior_config["cuda"],
        "lock": prior_config["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 1800,
        "inner_timeout_seconds": 1680,
        "flags": FLAGS,
    }
    return config, files


def build() -> dict[str, Any]:
    for name in ("protocol-h100-v1.json", "upload-v1", "upload-manifest-v1.json", "code-config-data-v1.tar.gz"):
        if (ROOT / name).exists():
            raise FileExistsError(name)
    config, files = protocol(inputs())
    config_path = ROOT / "protocol-h100-v1.json"
    write(config_path, config)
    files[config_path.name] = config_path
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for name, source in files.items():
        shutil.copyfile(source, stage / name)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {name: bind(stage / name, REMOTE / name) for name in files},
    }
    write(ROOT / "upload-manifest-v1.json", manifest)
    archive = ROOT / "code-config-data-v1.tar.gz"
    with archive.open("xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w|") as tar:
            for name in files:
                info = tar.gettarinfo(str(stage / name), arcname=name)
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ""
                with (stage / name).open("rb") as stream:
                    tar.addfile(info, stream)
    return {
        "config": bind(config_path, REMOTE / config_path.name),
        "manifest": bind(ROOT / "upload-manifest-v1.json", REMOTE_ROOT / "upload-manifest-v1.json"),
        "archive": bind(archive, REMOTE_ROOT / archive.name),
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
