from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


diagnostic = load("routing_diagnostic", HERE / "routing_diagnostic.py")
stage_module = load("routing_stage_for_diagnostic_test", HERE / "routing_stage.py")


def canonical(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass
class Variant:
    name: str
    metadata: dict


@dataclass
class Pair:
    case_id: str
    category: str
    original: Variant
    counterfactual: Variant


def inventory():
    prepared = json.loads((HERE / "prepared-v4.json").read_text())
    pairs = []
    for row in prepared["pairs"]:
        case_id = row["case_id"]
        split = row["split"]
        category = row["category"]
        metadata = {"case_id": case_id, "split": split, "category": category}
        pairs.append(Pair(
            case_id, category, Variant("original", metadata),
            Variant("counterfactual", metadata),
        ))
    return pairs, prepared


def test_shared_teacher_store_rejects_drift(tmp_path: Path) -> None:
    store = diagnostic.TeacherReferenceStore(torch, tmp_path / "teachers")
    store.write("case:original:teacher", SimpleNamespace(logits=torch.ones(1, 2, 3)))
    loaded = store.load("case:original:teacher", "cpu")
    assert torch.equal(loaded.logits, torch.ones(1, 2, 3))
    Path(store.records["case:original:teacher"]["path"]).write_bytes(b"drift")
    with pytest.raises(diagnostic.RoutingDiagnosticError, match="binding"):
        store.load("case:original:teacher", "cpu")


def test_full_three_role_diagnostic_runs_only_after_endpoint_fixation(tmp_path: Path) -> None:
    pairs, prepared = inventory()
    indexed = {pair.case_id: pair for pair in pairs}
    opens = {"current": 0, "maximum": 0}

    @contextmanager
    def pair_loader(case_id: str):
        opens["current"] += 1
        opens["maximum"] = max(opens["maximum"], opens["current"])
        try:
            yield indexed[case_id]
        finally:
            opens["current"] -= 1

    class Adapter(nn.Module):
        def __init__(self, role: str) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([1.0]), requires_grad=False)
            self.role = role

    @contextmanager
    def endpoint(role: str):
        yield Adapter(role)

    runtime = SimpleNamespace(
        teacher=lambda _variant: SimpleNamespace(
            logits=torch.tensor([[[0.0, 1.0], [1.0, 0.0]]]), target_content=None
        )
    )

    class Stage:
        teacher_reference = staticmethod(lambda runtime, variant: runtime.teacher(variant))

        @staticmethod
        def diagnose_direction(
            _torch, _pair_train, _runtime, adapter, matching, _crossed, **_kwargs
        ):
            return {
                "checkpoint_role": adapter.role,
                "case_id": matching.metadata["case_id"],
                "split": matching.metadata["split"],
                "category": matching.metadata["category"],
                "variant": matching.name,
            }

    evidence = {
        role: {
            "fixed": True,
            "role": role,
            "arm": "broad" if role == "parent" else role,
            "step": 116 if role == "parent" else 128,
            "sha256": str(index) * 64,
            "parameter_manifest": {"role": role, "weight": 1.0},
        }
        for index, role in enumerate(diagnostic.ROLES, 1)
    }
    summary = diagnostic.run_diagnostics(
        torch,
        tmp_path,
        prepared,
        pairs,
        pair_loader=pair_loader,
        endpoint_loaders={role: lambda role=role: endpoint(role) for role in diagnostic.ROLES},
        runtime=runtime,
        pair_train=SimpleNamespace(),
        routing_stage=SimpleNamespace(
            validate_prepared=stage_module.validate_prepared,
            teacher_reference=Stage.teacher_reference,
            diagnose_direction=Stage.diagnose_direction,
        ),
        parameter_manifest=lambda adapter: {"role": adapter.role, "weight": 1.0},
        endpoint_evidence=evidence,
        canonical_sha256=canonical,
    )
    assert summary["rows"] == 384
    assert summary["teacher_forwards"] == 128
    assert summary["mapped_forwards"] == 1152
    assert opens == {"current": 0, "maximum": 1}

    bad = dict(evidence)
    bad["fixed"] = {"fixed": False}
    with pytest.raises(diagnostic.RoutingDiagnosticError, match="not fixed"):
        diagnostic.run_diagnostics(
            torch,
            tmp_path / "other",
            prepared,
            pairs,
            pair_loader=pair_loader,
            endpoint_loaders={role: lambda role=role: endpoint(role) for role in diagnostic.ROLES},
            runtime=runtime,
            pair_train=SimpleNamespace(),
            routing_stage=SimpleNamespace(
                validate_prepared=stage_module.validate_prepared,
                teacher_reference=Stage.teacher_reference,
                diagnose_direction=Stage.diagnose_direction,
            ),
            parameter_manifest=lambda adapter: {"role": adapter.role},
            endpoint_evidence=bad,
            canonical_sha256=canonical,
        )
