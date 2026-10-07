"""Build metadata/code bytes for the fixed paired training; no tensor access."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import stat
import types
from typing import Any

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
CAMPAIGN = STUDY.parent
SCREEN = STUDY / "workspace-cleanup-retry-v1"
REFERENCE = CAMPAIGN / "qwen-granite-cache-supervision-v1/training-v1"
REMOTE = "/home/ubuntu/model-mesh-20260926/qwen-granite-fresh-map-initialization-v1/matched-training-v1"
CODE = REMOTE + "/code-v1"
REFERENCE_CONFIG_SHA = (
    "d71406ad1ac8099de5fc335d4852149ef26c3552d85dfbe178f4113a6fae5d61"
)
SCREEN_CONFIG_SHA = "b991b32a5e352fbf91d80a1e3eaa3fc3f5cf28bd9329e41eed32bc0f1e88022d"
SCREEN_ACCEPTANCE_SHA = (
    "8114d11bc5d03ea200cd80ac855ea62272b7d8a18245198eb48833eac74bef08"
)
FIXED_PAYLOAD = {
    "proposal.md": (
        STUDY / "PROPOSAL.md",
        "5890b84c99221e567396f51ac9f245aecf51a075f6391cce77e914c041102759",
    ),
    "proposal-review.json": (
        STUDY / "proposal-independent-review-v1.json",
        "80ae41985e98ed4b5fcdafc55354ddabf5fbefc153029c568a66f750936ec01e",
    ),
    "stage1-acceptance.json": (
        SCREEN / "screen-independent-acceptance-v1.json",
        SCREEN_ACCEPTANCE_SHA,
    ),
    "stage1-result.json": (
        SCREEN / "result-v1.json",
        "1a5e12b53d47b8eab31a338f23b8e12a40929ed1c6ecb58e7d26a19ffe340638",
    ),
    "stage1-summary.json": (
        SCREEN / "summary-v1.json",
        "f73510023340802c996a0ac892183b95b32bd85509b88a620e3e1a22375158bc",
    ),
    "fresh-dev-acceptance.json": (
        STUDY / "cohort-v1/cohort-independent-acceptance-v1.json",
        "9e676db5e629060dd5fead36a46070a4a753d9714ddb8bf7ac28904568d98223",
    ),
    "fresh-dev-cohort.json": (
        STUDY / "cohort-v1/data-v1/cases-v1.json",
        "c66dd295ce08778905c9a1b8a4f02f56137e8402960dbdcab9c44c5316ac6962",
    ),
    "resource-projection.json": (
        ROOT / "resource-projection-v1.json",
        "f1858879e85d7b99f65024767d3374fcb90453b3e268a1b9d194def774ebaac8",
    ),
}
CODE_FILES = (
    "training_phase.py",
    "pure_kl_training.py",
    "train_initialized_arm.py",
    "bounded_launcher.py",
    "collect_training.py",
)


def read(path: Path) -> bytes:
    if path.suffix not in {".json", ".jsonl", ".py", ".md"}:
        raise ValueError("Only metadata/code may enter the payload")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Regular metadata/code file required")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(fd)
        current = path.lstat()
        identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_mode)  # noqa: E731
        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != before.st_size
        ):
            raise ValueError("Metadata/code changed during read")
        return raw
    finally:
        os.close(fd)


def binding(raw: bytes, path: str | Path) -> dict[str, Any]:
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def bound(path: Path, sha: str) -> bytes:
    raw = read(path)
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("Fixed input changed: " + str(path))
    return raw


def prepare_payload() -> tuple[dict[str, bytes], dict[str, Any]]:
    """Return bytes only. Independent review and the operator own publication."""
    files = {name: bound(path, sha) for name, (path, sha) in FIXED_PAYLOAD.items()}
    files.update({name: read(ROOT / name) for name in CODE_FILES})
    files["resource-review.json"] = read(ROOT / "resource-independent-review-v1.json")
    screen = json.loads(bound(SCREEN / "protocol-gh200-v1.json", SCREEN_CONFIG_SHA))
    reference_raw = bound(REFERENCE / "protocol-gh200-v1.json", REFERENCE_CONFIG_SHA)
    reference = json.loads(reference_raw)
    acceptance = json.loads(files["stage1-acceptance.json"])
    physical = read(SCREEN / "physical-v1.json")
    if binding(physical, acceptance["physical"]["path"]) != acceptance["physical"]:
        raise ValueError("Stage1 physical closure changed")
    files["stage1-physical.json"] = physical
    driver = types.ModuleType("paired_training_contract")
    driver.__file__ = str(ROOT / "training_phase.py")
    exec(compile(files["training_phase.py"], driver.__file__, "exec"), driver.__dict__)

    def staged(name: str) -> dict[str, Any]:
        return binding(files[name], CODE + "/" + name)

    config = dict(
        schema=driver.CONFIG_SCHEMA,
        worker_id="gh200",
        seed=driver.SEED,
        proposal=staged("proposal.md"),
        proposal_review=staged("proposal-review.json"),
        stage1_acceptance=staged("stage1-acceptance.json"),
        stage1_result=staged("stage1-result.json"),
        stage1_summary=staged("stage1-summary.json"),
        stage1_physical_closure=staged("stage1-physical.json"),
        stage1_driver=screen["code"]["driver"],
        stage1_config=binding(
            bound(SCREEN / "protocol-gh200-v1.json", SCREEN_CONFIG_SHA),
            str(
                Path(screen["code"]["driver"]["path"]).parent / "protocol-gh200-v1.json"
            ),
        ),
        fresh_dev_acceptance=staged("fresh-dev-acceptance.json"),
        fresh_dev_cohort=staged("fresh-dev-cohort.json"),
        reference_training_phase=reference["code"]["driver"],
        reference_training_config=binding(
            reference_raw,
            str(
                Path(reference["code"]["driver"]["path"]).parent
                / "protocol-gh200-v1.json"
            ),
        ),
        training_data=reference["data"],
        training_data_acceptance=reference["data_acceptance"],
        training_source_manifest=reference["training_source_manifest"],
        accepted_target_model_manifest=reference["accepted_target_model_manifest"],
        pure_kl_training=staged("pure_kl_training.py"),
        train_initialized_arm=staged("train_initialized_arm.py"),
        helpers={name: reference["helpers"][name] for name in driver.BASE_HELPERS},
        code={
            "driver": staged("training_phase.py"),
            "launcher": staged("bounded_launcher.py"),
            "collector": staged("collect_training.py"),
        },
        training=copy.deepcopy(driver.TRAINING),
        tensor_budget=copy.deepcopy(driver.TENSOR_BUDGET),
        resource_projection=staged("resource-projection.json"),
        resource_projection_review=staged("resource-review.json"),
        cuda=copy.deepcopy(screen["cuda"]),
        lock=copy.deepcopy(screen["lock"]),
        output_root=REMOTE + "/attempt-v1",
        timeout_seconds=3600,
        inner_timeout_seconds=3480,
        flags=copy.deepcopy(driver.FLAGS),
    )
    for key in (
        "measurement_selection",
        "initialization_capture_candidate",
        "initialization_capture_stats",
        "source_capture_metadata",
        "target_capture_metadata",
        "exact_map_initializer",
        "exact_map_initializer_review",
    ):
        config[key] = copy.deepcopy(screen[key])
    if set(config) != driver.TOP_KEYS:
        raise ValueError("Builder and producer config contracts differ")
    files["protocol-gh200-v1.json"] = (
        json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    if any(
        Path(name).name != name or Path(name).suffix not in {".py", ".md", ".json"}
        for name in files
    ):
        raise ValueError("Unsafe payload name")
    return files, config
