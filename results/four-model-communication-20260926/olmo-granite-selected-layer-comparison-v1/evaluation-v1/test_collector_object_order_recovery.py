"""Execute the exact checkpoint validation block after producer JSON round-trip."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert spec and spec.loader
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def fixture():
    recovery = module("collect_evaluation_recovery_v1")
    config = json.loads((HERE / "protocol-h100-v1.json").read_text())
    anchor = json.loads((HERE / "checkpoint-stat-identities-v1.json").read_text())
    names = (
        "normalized_depth_checkpoint", "primary_monotone_checkpoint",
        "normalized_depth_seeded_checkpoint", "primary_monotone_seeded_checkpoint",
    )
    stats = dict(zip(names, anchor["files"], strict=True))
    checkpoint = json.loads(json.dumps({
        "schema": "olmo-granite-selected-layer-comparison-evaluation-checkpoint-identities/v1",
        "before": stats, "after": stats, "unchanged": True, **recovery.FLAGS,
    }, sort_keys=True))
    assert list(checkpoint["before"]) != list(names)
    return config, anchor, checkpoint


def run_block(checker, config, anchor, checkpoint):
    start = checker.REMOTE_CHECK.index("checkpoint=read(run/'checkpoint-identities.json')")
    end = checker.REMOTE_CHECK.index("source_manifest=read(", start)

    def read(path):
        return checkpoint if Path(path).name == "checkpoint-identities.json" else anchor

    namespace = {
        "read": read, "flags": lambda *_: None,
        "run": Path("/fixed/run"), "pathlib": __import__("pathlib"),
        "config": config, "result": {"checkpoint_identities": {}},
        "same": lambda *_: True,
    }
    exec(compile(checker.REMOTE_CHECK[start:end], "checkpoint_checker", "exec"), namespace)


def test_actual_sorted_producer_metadata_reproduces_original_failure_and_recovery():
    args = fixture()
    with pytest.raises(RuntimeError, match="checkpoint identities changed"):
        run_block(module("collect_evaluation"), *args)
    run_block(module("collect_evaluation_recovery_v1"), *args)


@pytest.mark.parametrize("mutation", ["missing", "extra", "before_after", "anchor_order", "identity"])
def test_changed_inventory_or_stat_identity_still_rejected(mutation):
    config, anchor, checkpoint = copy.deepcopy(fixture())
    name = "normalized_depth_checkpoint"
    if mutation == "missing":
        del checkpoint["before"][name]
        del checkpoint["after"][name]
    elif mutation == "extra":
        checkpoint["before"]["unexpected"] = {}
        checkpoint["after"]["unexpected"] = {}
    elif mutation == "before_after":
        checkpoint["after"][name]["inode"] += 1
    elif mutation == "anchor_order":
        anchor["files"].reverse()
    else:
        checkpoint["before"][name]["inode"] += 1
        checkpoint["after"][name]["inode"] += 1
    with pytest.raises(RuntimeError):
        run_block(module("collect_evaluation_recovery_v1"), config, anchor, checkpoint)


def test_only_remote_change_is_json_object_inventory_order():
    original = module("collect_evaluation")
    recovery = module("collect_evaluation_recovery_v1")
    assert recovery.REMOTE_CHECK == original.REMOTE_CHECK.replace(
        "list(checkpoint['before'])!=list(names)",
        "set(checkpoint['before'])!=set(names)",
    )
    assert original.REMOTE_CHECK.index("checkpoint=read(") < original.REMOTE_CHECK.index("prehash-metadata-validated")
    assert recovery.recovery_lineage()["original_failure_preceded_new_tensor_hashing"] is True

