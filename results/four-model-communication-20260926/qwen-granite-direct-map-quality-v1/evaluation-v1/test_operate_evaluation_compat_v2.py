from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
from types import ModuleType
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "direct_map_operator_compat_v2_test", HERE / "operate_evaluation_compat_v2.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def binding(path: Path, module: ModuleType) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": module.hashlib.sha256(raw).hexdigest(),
    }


def copy_prerequisites(root: Path, module: ModuleType) -> None:
    for name in (
        module.SELF.name,
        module.TEST.name,
        module.ORIGINAL.name,
        module.ORIGINAL_TEST.name,
        module.ORIGINAL_REVIEW.name,
        module.CPU_RECEIPT.name,
        module.CPU_STDOUT.name,
    ):
        shutil.copy2(HERE / name, root / name)
    files = {
        module.SELF.name: binding(root / module.SELF.name, module),
        module.TEST.name: binding(root / module.TEST.name, module),
    }
    review = {
        "schema": "qwen-granite-direct-map-quality-evaluation-operator-compatibility-review/v2",
        "verdict": "APPROVE_SORTED_CPU_HELPER_ORDER_COMPATIBILITY",
        "approved": True,
        "reviewed_by": "local_probe_review",
        "files": files,
        "original_operator": binding(root / module.ORIGINAL.name, module),
        "original_test": binding(root / module.ORIGINAL_TEST.name, module),
        "original_review": binding(root / module.ORIGINAL_REVIEW.name, module),
        "cpu_receipt": binding(root / module.CPU_RECEIPT.name, module),
        "cpu_stdout": binding(root / module.CPU_STDOUT.name, module),
        **module.FLAGS,
    }
    (root / module.REVIEW.name).write_text(json.dumps(review, sort_keys=True))


def test_actual_cpu_receipt_has_exact_sorted_original_helper_universe() -> None:
    module = load()
    cpu = module.validate_cpu_observation(
        (HERE / "root-validate-v1.json").read_bytes(),
        (HERE / "root-validate-v1.json.raw.stdout").read_bytes(),
    )
    assert cpu["imported_helpers"] == sorted(module.ORIGINAL_HELPERS)
    assert set(cpu["imported_helpers"]) == set(module.ORIGINAL_HELPERS)


@pytest.mark.parametrize(
    "helpers",
    [
        list(reversed(sorted(load().ORIGINAL_HELPERS))),
        sorted(load().ORIGINAL_HELPERS)[:-1],
        [*sorted(load().ORIGINAL_HELPERS), "unexpected_helper"],
    ],
)
def test_cpu_receipt_rejects_reordered_missing_and_extra_helpers(
    helpers: list[str],
) -> None:
    module = load()
    receipt = json.loads((HERE / "root-validate-v1.json").read_bytes())
    cpu = json.loads(
        (HERE / "root-validate-v1.json.raw.stdout").read_text().splitlines()[-1]
    )
    cpu["imported_helpers"] = helpers
    stdout = (json.dumps(cpu, sort_keys=True) + "\n").encode()
    receipt["stdout"] = stdout.decode()
    with pytest.raises(ValueError, match="sorted-helper"):
        module.validate_cpu_observation(json.dumps(receipt).encode(), stdout)


def test_prepare_compiles_cached_original_and_publishes_bound_claim(
    tmp_path: Path,
) -> None:
    module = load()
    copy_prerequisites(tmp_path, module)
    claim = tmp_path / module.CLAIM.name
    original, snapshots = module.prepare(root=tmp_path, claim_path=claim)
    assert original.__file__ == str((tmp_path / module.ORIGINAL.name).resolve())
    assert original.HELPERS == sorted(module.ORIGINAL_HELPERS)
    value = json.loads(claim.read_bytes())
    assert value["accepted_cpu_helper_order"] == sorted(module.ORIGINAL_HELPERS)
    assert value["files"]["original"] == binding(
        tmp_path / module.ORIGINAL.name, module
    )
    snapshots.revalidate()


def test_invalid_review_prevents_original_execution(tmp_path: Path) -> None:
    module = load()
    copy_prerequisites(tmp_path, module)
    original_path = tmp_path / module.ORIGINAL.name
    original_path.write_text("raise RuntimeError('original executed')\n")
    review_path = tmp_path / module.REVIEW.name
    review = json.loads(review_path.read_bytes())
    review["approved"] = False
    review["original_operator"] = binding(original_path, module)
    review_path.write_text(json.dumps(review, sort_keys=True))
    with pytest.raises(ValueError, match="compatibility review"):
        module.prepare(root=tmp_path, claim_path=tmp_path / "claim")


def test_same_size_wrapper_replacement_blocks_guarded_action(
    tmp_path: Path,
) -> None:
    module = load()
    copy_prerequisites(tmp_path, module)
    original, snapshots = module.prepare(root=tmp_path, claim_path=None)
    self_path = tmp_path / module.SELF.name
    raw = self_path.read_bytes()
    self_path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    with pytest.raises(ValueError, match="prerequisite changed"):
        snapshots.revalidate()
    assert original.HELPERS == sorted(module.ORIGINAL_HELPERS)
