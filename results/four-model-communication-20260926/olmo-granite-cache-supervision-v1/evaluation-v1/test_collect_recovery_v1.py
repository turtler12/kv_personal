"""Candidate metadata emitted by the frozen producer must remain validated."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import textwrap

import pytest


ROOT = Path(__file__).resolve().parent


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = load("collect_evaluation_recovery_v1")
original = load("collect_evaluation")
fixtures = load("test_collect_evaluation")


def measurement():
    case = fixtures.dev_data()["cases"][0]
    row = fixtures.measurement(case, "case-1")
    # Frozen evaluate_phase.py emits this candidate field before serialization.
    row["candidate"] = "pure_kl_primary_monotone"
    return row, case


def check_local(row, case):
    subject.validate_measurement_row(
        row, case, "case-1", candidate_label="pure_kl_primary_monotone",
        seeded_checkpoint=row["seeded_control_checkpoint"],
        native_reference=row["native_reference"],
    )


def check_remote(row, case):
    lines = subject.REMOTE_CHECK.splitlines()
    start = next(i for i, line in enumerate(lines) if "exact(row,{'case_id','article_sha256','bucket','candidate'" in line)
    block = textwrap.dedent("\n".join(lines[start:start + 2]))

    def exact(value, keys, label):
        if set(value) != keys:
            raise RuntimeError(label + " fields changed")

    def flags(value, _label):
        if any(value[k] is not False for k in subject.FLAGS):
            raise RuntimeError("measurement flags changed")

    env = {
        "row": row, "case": case, "label": "pure_kl_primary_monotone",
        "records": [{"file": row["native_reference"]}], "ids": [case["id"]],
        "config": {"seeded_untrained_checkpoint": row["seeded_control_checkpoint"]},
        "ARMS": subject.ARMS, "FLAGS": subject.FLAGS,
        "exact": exact, "flags": flags,
        "finite": lambda x: type(x) in (float, int) and math.isfinite(x),
    }
    exec(compile(block, "actual_remote_measurement_block", "exec"), env)


def test_producer_candidate_is_accepted_by_both_exact_checks():
    row, case = measurement()
    with pytest.raises(ValueError, match="fields"):
        original.validate_measurement_row(
            row, case, "case-1", candidate_label=row["candidate"],
            seeded_checkpoint=row["seeded_control_checkpoint"],
            native_reference=row["native_reference"],
        )
    check_local(row, case)
    check_remote(row, case)


@pytest.mark.parametrize("mutation", ["missing", "wrong", "extra", "mapping", "parity", "promotion"])
def test_candidate_and_existing_constraints_cannot_be_relaxed(mutation):
    row, case = measurement()
    if mutation == "missing":
        del row["candidate"]
    elif mutation == "wrong":
        row["candidate"] = "kl_cache_primary_monotone"
    elif mutation == "extra":
        row["unexpected"] = True
    elif mutation == "mapping":
        row["candidate_mapping"] = "normalized_depth"
    elif mutation == "parity":
        row["parity"]["passed"] = False
    else:
        row["quality_certified"] = True
    with pytest.raises(ValueError):
        check_local(row, case)
    with pytest.raises(RuntimeError):
        check_remote(row, case)


def test_only_two_remote_lines_change_and_hash_boundary_is_unchanged():
    before, after = original.REMOTE_CHECK.splitlines(), subject.REMOTE_CHECK.splitlines()
    changed = [(a, b) for a, b in zip(before, after, strict=True) if a != b]
    assert len(changed) == 2
    assert "'candidate'" in changed[0][1]
    assert "row['candidate']!=label" in changed[1][1]
    boundary = "print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)"
    assert original.REMOTE_CHECK.split(boundary)[1] == subject.REMOTE_CHECK.split(boundary)[1]
    assert subject.recovery_lineage()["original_failure_preceded_new_tensor_hashing"] is True


def test_recovery_refuses_different_failure(tmp_path, monkeypatch):
    (tmp_path / "collect_evaluation.py").write_bytes((ROOT / "collect_evaluation.py").read_bytes())
    (tmp_path / "evaluation-collector-error-v1.json").write_text("{}")
    monkeypatch.setattr(subject, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="failure changed"):
        subject.recovery_lineage()
