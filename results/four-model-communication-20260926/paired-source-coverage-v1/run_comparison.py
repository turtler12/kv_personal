"""Bind, replay, and exclusively publish the coverage development comparison."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

HERE = Path(__file__).resolve().parent
DIAGNOSTIC = HERE.parent / "counterfactual-logit-diagnostic"
ARMS = ("broad", "repetition")
FROZEN_FILES = {
    "decision_contract": (
        HERE / "development-decision-contract-v2.json",
        "01ef301c799c1ce9ea4fb712a448e6df274fe03106fea578a3c45670b05d3ba6",
        4767,
    ),
    "plan": (
        HERE / "PLAN.md",
        "d2c761d5893256c4af0de96ca436fcd7301164e2fa62c4990626e1014552c854",
        7697,
    ),
    "protocol": (
        DIAGNOSTIC / "protocol-v4.json",
        "69c67ce2d97ee8a98f6c84275de187d116fb39e9659a924692481ec046084c46",
        57595,
    ),
    "selection": (
        DIAGNOSTIC / "selection-v4.json",
        "bce5942249b645df2be16672cba1a23b1374996bc315b6263e083f8123043443",
        95343,
    ),
    "tokenization": (
        DIAGNOSTIC / "tokenization-v1.json",
        "b30c5c9e7bb027f0619ecc71148ef321bea32fd91806fae26931018a36302186",
        660893,
    ),
    "scorer": (
        DIAGNOSTIC / "scorer.py",
        "2ac24109b3ded04e7f31d5da57fe17e978e965191b4261170f84cf0e9596fff8",
        63294,
    ),
    "runtime_validate": (
        DIAGNOSTIC / "runtime_validate.py",
        "e7331ef6bf4b103943a2f48100b2ec4a9b2b2aea38f74526e3f9d3339a83d4be",
        15841,
    ),
    "runtime_config": (
        DIAGNOSTIC / "cuda-fp32-v1/remote-preflight-v4/plan-v4/runtime-config.json",
        "a6770aaf5acc2e22ee12e03186a4767fff7402ef758386ce5ce09a9578387e80",
        14576,
    ),
    "reference_score": (
        DIAGNOSTIC
        / "cuda-fp32-v1/retrieved-completion-v4/cuda-v4/recipient/score.json",
        "930af7d8566cd2ef1864f177dfdec3df1614f1d78bab200d6ced12b02eecd8f0",
        38070,
    ),
}
PREPARED = (
    HERE / "prepared-pairs-v1.json",
    "8c42f5f0d63a2138519d19f3c7ff6150dddb26b7594a41e844f8cc296e863239",
    342366,
)
CAPTURE_MANIFEST = (
    HERE / "retrieved-capture-v1/capture-v1/source/capture-manifest.json",
    "57d5a1f4540b979e9f71546049b4874ba7962b36ff1e2257ea4114241be25e04",
    10265312,
)
COMPARATOR_SHA256 = "3afffdca26d69b319b34896ed429500454693048876cfe752f4ab72b962730c5"
COMPARATOR_BYTES = 36471


class RunnerError(ValueError):
    """A retrieved or frozen comparison input is absent or changed."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _binding(path: Path, expected: tuple[str, int] | None = None) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise RunnerError(f"missing comparison input: {path}")
    record = {"path": str(path), "sha256": _sha256(path), "bytes": path.stat().st_size}
    if expected is not None and (record["sha256"], record["bytes"]) != expected:
        raise RunnerError(f"frozen comparison input changed: {path}")
    return record


def _frozen(record: tuple[Path, str, int]) -> dict[str, Any]:
    return _binding(record[0], (record[1], record[2]))


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RunnerError(f"cannot read {path}: {error}") from error
    if not isinstance(value, dict):
        raise RunnerError(f"expected JSON object: {path}")
    return value


def _load(name: str, record: Mapping[str, Any]) -> Any:
    path = Path(str(record["path"])).resolve()
    if _binding(path) != dict(record):
        raise RunnerError(f"module changed before import: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RunnerError(f"cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


def _validate_reference(frozen: Mapping[str, Mapping[str, Any]]) -> None:
    contract = _read(Path(str(frozen["decision_contract"]["path"])))
    reference = _read(Path(str(frozen["reference_score"]["path"])))
    fixed = contract.get("frozen_native_valid_case_ids")
    cases = reference.get("cases")
    observed = (
        [
            row.get("case_id")
            for row in cases
            if isinstance(row, dict) and row.get("native_valid") is True
        ]
        if isinstance(cases, list)
        else None
    )
    if (
        not isinstance(fixed, list)
        or len(fixed) != 30
        or observed != fixed
        or reference.get("quality_certified") is not False
        or reference.get("promotion_allowed") is not False
    ):
        raise RunnerError(
            "historical reference score or fixed 30-case inventory changed"
        )


def _protocol(arm: str) -> dict[str, Any]:
    path = HERE / f"evaluation-protocol-{arm}-v1.json"
    record = _binding(path)
    value = _read(path)
    if (
        value.get("schema") != "paired-source-coverage-evaluation-protocol/v1"
        or value.get("arm") != arm
        or value.get("timeout_seconds") != 8100
        or Path(str(value.get("output", ""))).name != f"evaluate-{arm}-v1"
        or value.get("quality_certified") is not False
        or value.get("promotion_allowed") is not False
        or value.get("training_allowed") is not False
    ):
        raise RunnerError(f"evaluation protocol {arm} changed")
    return record


def _training_protocol(arm: str) -> dict[str, Any]:
    path = HERE / f"training-protocol-{arm}-v1.json"
    record = _binding(path)
    value = _read(path)
    if (
        value.get("schema") != "paired-source-coverage-training-protocol/v1"
        or value.get("arm") != arm
        or value.get("updates") != 116
    ):
        raise RunnerError(f"training protocol {arm} changed")
    return record


def build_inputs(
    retrieved_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    retrieved_root = retrieved_root.resolve()
    frozen = {name: _frozen(record) for name, record in FROZEN_FILES.items()}
    _validate_reference(frozen)
    evaluations: dict[str, Any] = {}
    for arm in ARMS:
        name = f"evaluate-{arm}-v1"
        root = retrieved_root / name
        evaluations[arm] = {
            "protocol": _protocol(arm),
            "evaluation_plan": _binding(root / "evaluation-plan.json"),
            "result": _binding(root / "result.json"),
            "done": _binding(root / "DONE.json"),
            "exit": _binding(retrieved_root / f"{name}.exit.json"),
            "release": _binding(retrieved_root / f"{name}-release.json"),
            "raw_rows": _binding(root / "raw-rows.jsonl"),
            "score": _binding(root / "score.json"),
        }
    prepared = _frozen(PREPARED)
    capture_manifest = _frozen(CAPTURE_MANIFEST)
    train_fit = {}
    for arm in ARMS:
        protocol = _read(Path(evaluations[arm]["protocol"]["path"]))
        endpoint = protocol.get("inputs", {}).get("endpoint_result")
        if not isinstance(endpoint, Mapping):
            raise RunnerError(f"{arm} evaluation lacks endpoint result")
        root = retrieved_root / f"train-{arm}-v1"
        train_fit[arm] = {
            "stage_result": _binding(root / "result.json"),
            "stage_done": _binding(root / "DONE.json"),
            "stage_exit": _binding(retrieved_root / f"train-{arm}-v1.exit.json"),
            "stage_release": _binding(retrieved_root / f"train-{arm}-v1-release.json"),
            "training_protocol": _training_protocol(arm),
            "capture_manifest": capture_manifest,
            "training_rows": _binding(root / "training.jsonl"),
            "margin_rows": _binding(root / "train-margins.jsonl"),
            "prepared": prepared,
        }
        links = {
            "stage_result": "endpoint_result",
            "stage_done": "endpoint_done",
            "stage_exit": "endpoint_exit",
            "stage_release": "endpoint_release",
            "training_protocol": "training_protocol",
        }
        protocol_inputs = protocol.get("inputs")
        if not isinstance(protocol_inputs, Mapping) or any(
            not isinstance(protocol_inputs.get(remote), Mapping)
            or any(
                train_fit[arm][local].get(key) != protocol_inputs[remote].get(key)
                for key in ("sha256", "bytes")
            )
            for local, remote in links.items()
        ):
            raise RunnerError(
                f"{arm} local TRAIN lifecycle differs from evaluated endpoint"
            )
    return frozen, evaluations, train_fit


def _write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def run_comparison(retrieved_root: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    frozen, evaluations, train_fit = build_inputs(retrieved_root)
    scorer = _load("coverage_frozen_scorer", frozen["scorer"])
    validator = _load("coverage_frozen_runtime_validate", frozen["runtime_validate"])
    comparator_record = _binding(
        HERE / "compare_arms.py", (COMPARATOR_SHA256, COMPARATOR_BYTES)
    )
    comparator = _load("coverage_compare_arms", comparator_record)
    result = comparator.compare_arms(
        scorer, validator, frozen=frozen, evaluations=evaluations, train_fit=train_fit
    )
    if not isinstance(result, dict):
        raise RunnerError("comparison did not return a JSON object")
    result["publisher"] = {
        "comparator": comparator_record,
        "run_comparison_sha256": _sha256(Path(__file__).resolve()),
    }
    _write(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieved-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_comparison(args.retrieved_root, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "advance_larger_development": result.get("advance_larger_development"),
                "quality_certified": False,
                "promotion_allowed": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

__all__ = ["RunnerError", "build_inputs", "run_comparison"]
