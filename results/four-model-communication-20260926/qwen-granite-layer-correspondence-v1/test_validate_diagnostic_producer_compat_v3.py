from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import random
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent


def load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


COMPAT = load("producer_compat_v3", HERE / "validate_diagnostic_producer_compat_v3.py")
FROZEN = load("frozen_validator_v2_test", HERE / "validate_diagnostic.py")
FIXTURE = load("frozen_validator_fixture", HERE / "test_validate_diagnostic.py")


def encode(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def rebound(files: dict[str, bytes], closure: dict[str, Any]) -> None:
    closure["metadata_files"] = {name: COMPAT.binding(raw) for name, raw in files.items()}


def producer_fixture() -> tuple[dict[str, Any], dict[str, Any], dict[str, bytes], dict[str, Any]]:
    protocol, edge, files, closure = FIXTURE.make_evidence()
    frozen_name = "run-v1/FROZEN-MAPPINGS.json"
    inner_name = "run-v1/inner-probe.json"
    result_name = "run-v1/result.json"
    done_name = "run-v1/DONE.json"
    frozen = json.loads(files[frozen_name])
    inner = frozen["inner_probe"]
    rng = random.Random(20261005)
    anchors = {kind: [rng.uniform(-0.7, 0.7) for _ in range(40)] for kind in ("k", "v")}
    for kind in ("k", "v"):
        inner[f"anchor_{kind}_r2"] = anchors[kind]
        inner[f"{kind}_r2"] = [[anchors[kind][target] + source * 0.75
                                 + rng.uniform(-0.2, 0.2) + ((-1.0) ** target) * 1e-12
                                 for target in range(40)] for source in range(36)]
    scores = [[sum(inner[f"{kind}_r2"][source][target]
                       - inner[f"anchor_{kind}_r2"][target] for kind in ("k", "v")) / 2.0
               for target in range(40)] for source in range(36)]
    policy = frozen["selection_score_policy"]
    policy["scores"] = scores
    for kind in ("k", "v"):
        policy[f"informative_{kind}_mean_delta_by_source"] = COMPAT.producer_means(inner, kind)
    assert any(COMPAT.producer_means(inner, kind) != COMPAT.legacy_means(inner, kind)
               for kind in ("k", "v"))
    files[inner_name] = encode({"probe": inner, **FIXTURE.FLAGS})
    files[frozen_name] = encode(frozen)
    result = json.loads(files[result_name])
    result["frozen_mappings_sha256"] = hashlib.sha256(files[frozen_name]).hexdigest()
    for comparison in result["comparisons"].values():
        for section_name in ("k", "v", "k_cka", "v_cka"):
            section = comparison[section_name]
            section["paired_document_bootstrap"] = COMPAT.producer_bootstrap(
                section["paired_document_deltas"])
    files[result_name] = encode(result)
    done = json.loads(files[done_name])
    done["result_sha256"] = hashlib.sha256(files[result_name]).hexdigest()
    files[done_name] = encode(done)
    rebound(files, closure)
    return protocol, edge, files, closure


def test_exact_randomized_producer_arithmetic_passes_all_frozen_gates() -> None:
    protocol, edge, files, closure = producer_fixture()
    with pytest.raises(FROZEN.DiagnosticValidationError, match="v2 selection score summary changed"):
        FROZEN.validate(protocol, edge, files, closure)
    result = COMPAT.validate(protocol, edge, files, closure)
    assert result["validated"] is True
    assert result["cases"] == 128
    assert result["metadata_files"] == 147


def test_rejects_coherently_rebound_ordinary_sum_in_original_evidence() -> None:
    protocol, edge, files, closure = producer_fixture()
    name = "run-v1/FROZEN-MAPPINGS.json"
    frozen = json.loads(files[name])
    inner = frozen["inner_probe"]
    for kind in ("k", "v"):
        frozen["selection_score_policy"][
            f"informative_{kind}_mean_delta_by_source"
        ] = COMPAT.legacy_means(inner, kind)
    files[name] = encode(frozen)
    result = json.loads(files["run-v1/result.json"])
    result["frozen_mappings_sha256"] = hashlib.sha256(files[name]).hexdigest()
    files["run-v1/result.json"] = encode(result)
    done = json.loads(files["run-v1/DONE.json"])
    done["result_sha256"] = hashlib.sha256(files["run-v1/result.json"]).hexdigest()
    files["run-v1/DONE.json"] = encode(done)
    rebound(files, closure)
    with pytest.raises(COMPAT.ProducerCompatibilityError, match="math.fsum summary changed"):
        COMPAT.validate(protocol, edge, files, closure)


def test_rejects_original_binding_tamper_before_adaptation() -> None:
    protocol, edge, files, closure = producer_fixture()
    files["run.log"] += b"tamper"
    with pytest.raises(COMPAT.ProducerCompatibilityError, match="original physical binding changed"):
        COMPAT.validate(protocol, edge, files, closure)


@pytest.mark.parametrize("stale", ["result_to_frozen", "done_to_result"])
def test_rejects_coherently_rebound_stale_original_crosslinks(stale: str) -> None:
    protocol, edge, files, closure = producer_fixture()
    if stale == "result_to_frozen":
        frozen = json.loads(files["run-v1/FROZEN-MAPPINGS.json"])
        frozen["unix"] += 0.0001
        files["run-v1/FROZEN-MAPPINGS.json"] = encode(frozen)
        expected = "original result does not bind frozen mappings"
    else:
        result = json.loads(files["run-v1/result.json"])
        result["interpretation"] += " "
        files["run-v1/result.json"] = encode(result)
        expected = "original DONE does not bind result"
    rebound(files, closure)
    with pytest.raises(COMPAT.ProducerCompatibilityError, match=expected):
        COMPAT.validate(protocol, edge, files, closure)


def test_bootstrap_alpha_expression_difference_is_detected_exactly() -> None:
    differences = 0
    for seed in range(16):
        rng = random.Random(seed)
        values = [rng.uniform(-3.0, 3.0) for _ in range(64)]
        frozen = FROZEN._bootstrap(values)
        array = np.asarray(values, dtype=np.float64)
        generator = np.random.default_rng(2026100117)
        indices = generator.integers(0, len(array), size=(10_000, len(array)))
        means = array[indices].mean(axis=1, dtype=np.float64)
        alpha = (1.0 - 0.95) / 2.0
        lower, upper = np.quantile(means, [alpha, 1.0 - alpha])
        producer = COMPAT.producer_bootstrap(values)
        assert producer is not None
        assert producer["lower"] == float(lower)
        assert producer["upper"] == float(upper)
        differences += (frozen["lower"], frozen["upper"]) != (
            producer["lower"], producer["upper"])
    assert differences > 0


def test_only_private_copies_are_adapted() -> None:
    protocol, edge, files, closure = producer_fixture()
    files_before = copy.deepcopy(files)
    closure_before = copy.deepcopy(closure)
    COMPAT.validate(protocol, edge, files, closure)
    assert files == files_before
    assert closure == closure_before
