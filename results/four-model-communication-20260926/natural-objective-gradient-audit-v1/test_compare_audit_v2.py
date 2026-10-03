from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
V1_SHA256 = "5b82e4ece5dafc1ef73caf4ef9d4eeef7d0bc349f0ce5bab761d8807b5501e41"
SPEC = importlib.util.spec_from_file_location("audit_compare_v2", HERE / "compare_audit_v2.py")
assert SPEC is not None and SPEC.loader is not None
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)


def _production() -> tuple[dict, dict]:
    cases = json.loads((HERE / "cases-v1.json").read_text())
    row = json.loads((HERE / "retrieved-v1/gh200/run-v1/recipient/endpoint/measurements.jsonl")
                     .read_text().splitlines()[0])
    case = next(value for value in cases["cases"] if value["id"] == row["case_id"])
    return row, case


def test_v1_is_preserved_byte_exact() -> None:
    assert hashlib.sha256((HERE / "compare_audit.py").read_bytes()).hexdigest() == V1_SHA256


def test_actual_production_row_validates_with_objective_value_key_mapping() -> None:
    row, case = _production()
    assert set(row["gradient_audit"]["values"]) == {
        "ce", "kl_native_to_mapped", "normalized_prefix_cache_mse",
    }
    compare._validate_audit(
        row["gradient_audit"], case["render_checks"]["phi3"]["target_ids"]["sha256"],
        case["id"], case["prefix_bucket"],
    )


def test_zero_mse_uses_normalized_cache_value_key_without_keyerror() -> None:
    row, case = _production()
    audit = copy.deepcopy(row["gradient_audit"])
    audit["values"]["normalized_prefix_cache_mse"] = 0.0
    audit["gradients"]["mse"]["mapped_content"] = {"norm": 0.0, "norm_squared": 0.0}
    # This mutation is arithmetically inconsistent later in the record, but must reach that
    # fail-closed check rather than indexing a nonexistent values['mse'] key.
    try:
        compare._validate_audit(
            audit, case["render_checks"]["phi3"]["target_ids"]["sha256"],
            case["id"], case["prefix_bucket"],
        )
    except compare.ComparisonError:
        pass
