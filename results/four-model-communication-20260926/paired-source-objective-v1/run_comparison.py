"""Construct and run the frozen paired-source development comparison locally."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Mapping


HERE = Path(__file__).resolve().parent
DIAGNOSTIC = HERE.parent / "counterfactual-logit-diagnostic"
ARMS = ("parent", "control", "sensitivity")

FROZEN_FILES = {
    "decision_contract": (HERE / "development-decision-contract-v1.json", "2bc580e3c8f911ba1613dc7b372268415c1201cb8b8adb5f42e49a21ffbada72", 2497),
    "plan": (HERE / "PLAN.md", "70fe579028bfe925fc0ecbf4a2ed627319fd8aac983420e339dea91d743ca396", 4403),
    "protocol": (DIAGNOSTIC / "protocol-v4.json", "69c67ce2d97ee8a98f6c84275de187d116fb39e9659a924692481ec046084c46", 57595),
    "selection": (DIAGNOSTIC / "selection-v4.json", "bce5942249b645df2be16672cba1a23b1374996bc315b6263e083f8123043443", 95343),
    "tokenization": (DIAGNOSTIC / "tokenization-v1.json", "b30c5c9e7bb027f0619ecc71148ef321bea32fd91806fae26931018a36302186", 660893),
    "scorer": (DIAGNOSTIC / "scorer.py", "2ac24109b3ded04e7f31d5da57fe17e978e965191b4261170f84cf0e9596fff8", 63294),
    "runtime_validate": (DIAGNOSTIC / "runtime_validate.py", "e7331ef6bf4b103943a2f48100b2ec4a9b2b2aea38f74526e3f9d3339a83d4be", 15841),
    "runtime_config": (DIAGNOSTIC / "cuda-fp32-v1/remote-preflight-v4/plan-v4/runtime-config.json", "a6770aaf5acc2e22ee12e03186a4767fff7402ef758386ce5ce09a9578387e80", 14576),
    "reference_score": (DIAGNOSTIC / "cuda-fp32-v1/retrieved-completion-v4/cuda-v4/recipient/score.json", "930af7d8566cd2ef1864f177dfdec3df1614f1d78bab200d6ced12b02eecd8f0", 38070),
}
V1_PROTOCOLS = {
    "parent": (HERE / "evaluation-protocol-parent-v1.json", "027bdaac07fe0e58dd77c399201651ec8b4ccbdb3ba78030116f70df86f13014", 4193),
    "control": (HERE / "evaluation-protocol-control-v1.json", "2bdf6c77407f8739d69641b6c45d210e47c763f1927c7c24f543e189c7c8cffa", 5851),
    "sensitivity": (HERE / "evaluation-protocol-sensitivity-v1.json", "6659793f2f0df0bdac967161cd3e26459898ba8e1949b15bfe19d68f4ab72acc", 5887),
}
V2_PROTOCOLS = {
    "parent": (HERE / "evaluation-protocol-parent-v2.json", "3bafb12efecd3c0e05e35a3e8c312b2a3c5f53488ed0accbbb9aab120ece7565", 4193),
    "control": (HERE / "evaluation-protocol-control-v2.json", "194738c30465b6531d072d4d310aaae10195b29cea9976629263e8ef702d54ff", 5851),
    "sensitivity": (HERE / "evaluation-protocol-sensitivity-v2.json", "9b6b479887176f6755067df1e3f22a519eb25523b2b4ff633fc11368135ffc39", 5887),
}
PROTOCOLS = {1: V1_PROTOCOLS, 2: V2_PROTOCOLS}
TRAIN_ROOTS = {
    "control": HERE / "retrieved-control-v1/train-control-v1",
    "sensitivity": HERE / "retrieved-sensitivity-v1/train-sensitivity-v1",
}
PREPARED = (HERE / "prepared-pairs-v3.json", "227203a8ade2e533e0ae2a1c2043cf94d77b94265824c6ce442966079f3e50eb", 188530)
COMPARATOR = (HERE / "compare_arms.py", "b3b5f4233192944b8868e5b0c4c46d26fe347b06d08ff7b80206df47ebc7e1c3", 28660)


class RunnerError(ValueError):
    """A retrieved or frozen comparison input is absent or changed."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _binding(path: Path, *, expected: tuple[str, int] | None = None) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise RunnerError(f"missing comparison input: {path}")
    size = path.stat().st_size
    digest = _sha256(path)
    if expected is not None and (digest, size) != expected:
        raise RunnerError(f"frozen comparison input changed: {path}")
    return {"path": str(path), "sha256": digest, "bytes": size}


def _frozen_binding(record: tuple[Path, str, int]) -> dict[str, Any]:
    path, digest, size = record
    return _binding(path, expected=(digest, size))


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RunnerError(f"cannot read {path}: {error}") from error
    if not isinstance(value, dict):
        raise RunnerError(f"expected JSON object: {path}")
    return value


def _validate_reference(frozen: Mapping[str, Mapping[str, Any]]) -> None:
    contract = _read_json(Path(str(frozen["decision_contract"]["path"])))
    reference = _read_json(Path(str(frozen["reference_score"]["path"])))
    fixed = contract.get("frozen_native_valid_case_ids")
    cases = reference.get("cases")
    observed = [
        row.get("case_id") for row in cases
        if isinstance(row, dict) and row.get("native_valid") is True
    ] if isinstance(cases, list) else None
    if (
        contract.get("reference_score_sha256") != frozen["reference_score"]["sha256"]
        or not isinstance(fixed, list)
        or len(fixed) != 30
        or observed != fixed
        or reference.get("quality_certified") is not False
        or reference.get("promotion_allowed") is not False
    ):
        raise RunnerError("historical reference score or fixed 30-case inventory changed")


def _load_module(name: str, binding: Mapping[str, Any]) -> Any:
    path = Path(str(binding["path"])).resolve()
    if _binding(path) != dict(binding):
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


def _protocol_binding(arm: str, run_version: int) -> dict[str, Any]:
    if run_version not in PROTOCOLS:
        raise RunnerError("run version must be 1 or 2")
    binding = _frozen_binding(PROTOCOLS[run_version][arm])
    value = _read_json(Path(binding["path"]))
    expected_timeout = 2400 if run_version == 1 else 8100
    if (
        value.get("schema") != "paired-source-evaluation-protocol/v1"
        or value.get("arm") != arm
        or value.get("timeout_seconds") != expected_timeout
        or Path(str(value.get("output", ""))).name != f"evaluate-{arm}-v{run_version}"
        or value.get("quality_certified") is not False
        or value.get("promotion_allowed") is not False
        or value.get("training_allowed") is not False
    ):
        raise RunnerError(f"evaluation protocol {arm}/v{run_version} changed")
    return binding


def build_inputs(
    retrieved_root: Path, *, run_version: int = 2,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Bind the exact frozen inputs and planned local retrieval layout."""
    retrieved_root = retrieved_root.resolve()
    frozen = {name: _frozen_binding(record) for name, record in FROZEN_FILES.items()}
    _validate_reference(frozen)
    evaluations: dict[str, Any] = {}
    for arm in ARMS:
        arm_name = f"evaluate-{arm}-v{run_version}"
        arm_root = retrieved_root / arm_name
        protocol = _protocol_binding(arm, run_version)
        evaluations[arm] = {
            "protocol": protocol,
            "evaluation_plan": _binding(arm_root / "evaluation-plan.json"),
            "result": _binding(arm_root / "result.json"),
            "done": _binding(arm_root / "DONE.json"),
            "exit": _binding(retrieved_root / f"{arm_name}.exit.json"),
            "release": _binding(retrieved_root / f"{arm_name}-release.json"),
            "raw_rows": _binding(arm_root / "raw-rows.jsonl"),
            "score": _binding(arm_root / "score.json"),
        }
    prepared = _frozen_binding(PREPARED)
    train_fit = {}
    for arm in ("control", "sensitivity"):
        root = TRAIN_ROOTS[arm]
        train_fit[arm] = {
            "stage_result": _binding(root / "result.json"),
            "training_rows": _binding(root / "training.jsonl"),
            "margin_rows": _binding(root / "train-margins.jsonl"),
            "prepared": prepared,
        }
        endpoint = _read_json(Path(evaluations[arm]["protocol"]["path"]))["inputs"]["endpoint_result"]
        if any(train_fit[arm]["stage_result"].get(key) != endpoint.get(key)
               for key in ("sha256", "bytes")):
            raise RunnerError(f"{arm} local TRAIN result differs from evaluated endpoint")
    return frozen, evaluations, train_fit


def _write_exclusive(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def run_comparison(
    retrieved_root: Path,
    output: Path,
    *,
    run_version: int = 2,
    compare_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Replay the comparison and publish one exclusive local JSON result."""
    if output.exists():
        raise FileExistsError(output)
    frozen, evaluations, train_fit = build_inputs(
        retrieved_root, run_version=run_version,
    )
    scorer = _load_module("paired_source_frozen_scorer", frozen["scorer"])
    runtime_validate = _load_module("paired_source_frozen_runtime_validate", frozen["runtime_validate"])
    if compare_fn is None:
        comparator_binding = _frozen_binding(COMPARATOR)
        comparator = _load_module("paired_source_approved_compare_arms", comparator_binding)
        compare_fn = comparator.compare_arms
    assert compare_fn is not None
    result = compare_fn(
        scorer, runtime_validate, frozen=frozen, evaluations=evaluations,
        train_fit=train_fit,
    )
    if not isinstance(result, dict):
        raise RunnerError("comparison did not return a JSON object")
    _write_exclusive(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieved-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-version", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    result = run_comparison(
        args.retrieved_root, args.output, run_version=args.run_version,
    )
    print(json.dumps({
        "output": str(args.output.resolve()),
        "advance_larger_development": result.get("advance_larger_development"),
        "quality_certified": False,
        "promotion_allowed": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()


__all__ = ["RunnerError", "build_inputs", "run_comparison"]
