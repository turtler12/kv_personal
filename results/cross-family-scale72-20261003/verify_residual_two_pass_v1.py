"""CPU-only proof of the residual-only two-pass training protocol."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random


FROZEN = ("selected", "x_mean", "x_scale", "y_mean", "y_scale", "weight", "bias")
RESIDUAL = ("down", "up")
STEPS = tuple(range(0, 1025, 128))
PARAMETER_COUNTS = {
    "weight": 80 * 4096 * 2048,
    "bias": 80 * 2048,
    "down": 80 * 4096 * 64,
    "up": 80 * 64 * 2048,
}
POLICY = {
    "mode": "residual-only",
    "trainable_parameters": ["down", "up"],
    "frozen_parameters": ["weight", "bias"],
    "immutable_buffers_after_ridge": [
        "selected", "x_mean", "x_scale", "y_mean", "y_scale"
    ],
}


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def digest_json(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def compare_checkpoint(reference: dict, current: dict, *, step: int) -> dict:
    import torch

    assert set(current) == set(reference) == set(FROZEN) | set(RESIDUAL)
    for name in FROZEN:
        assert torch.equal(reference[name], current[name]), f"frozen state changed: {name}"
    finite = True
    for name, value in current.items():
        assert value.shape == reference[name].shape and value.dtype == reference[name].dtype
        if value.is_floating_point():
            finite = finite and bool(torch.isfinite(value).all())
    assert finite
    changed = [name for name in RESIDUAL if not torch.equal(reference[name], current[name])]
    if step == 0:
        assert not changed and torch.count_nonzero(current["up"]).item() == 0
    else:
        assert changed == list(RESIDUAL) and torch.count_nonzero(current["up"]).item() > 0
    return {
        "step": step,
        "frozen_state_bit_identical": True,
        "all_floating_state_finite": True,
        "changed_residual_parameters": changed,
    }


def assert_all_state_equal(left: dict, right: dict) -> None:
    import torch

    assert set(left) == set(right)
    for name in left:
        assert left[name].shape == right[name].shape
        assert left[name].dtype == right[name].dtype
        assert torch.equal(left[name], right[name]), f"mapper state differs: {name}"


def verify_training_order(candidate_events: list[dict], parent_events: list[dict],
                          train_cases: list[dict], seed: int) -> dict:
    candidate = [row for row in candidate_events if row.get("stage") == "training"]
    parent = [row for row in parent_events if row.get("stage") == "training"]
    assert len(candidate) == 1024 and len(parent) == len(train_cases) == 512
    assert [row.get("step") for row in candidate] == list(range(1, 1025))
    assert [row.get("step") for row in parent] == list(range(1, 513))
    assert all(row.get("total") == 1024 for row in candidate)
    assert all(row.get("total") == 512 for row in parent)
    candidate_ids = [row.get("case_id") for row in candidate]
    parent_ids = [row.get("case_id") for row in parent]
    assert candidate_ids[:512] == parent_ids
    counts = Counter(candidate_ids)
    case_ids = [case["id"] for case in train_cases]
    assert set(counts) == set(case_ids) and set(counts.values()) == {2}

    rng = random.Random(seed + 100)
    expected: list[str] = []
    for _ in range(2):
        order = list(range(len(train_cases)))
        rng.shuffle(order)
        expected.extend(case_ids[index] for index in reversed(order))
    assert candidate_ids == expected and parent_ids == expected[:512]
    for row in candidate:
        assert row.get("questions") == 16 and row.get("supervised_tokens") == 32
        assert all(
            isinstance(row.get(field), (int, float))
            and not isinstance(row[field], bool)
            and math.isfinite(row[field])
            for field in ("loss", "ce", "mse", "gradient_norm")
        )
    return {
        "candidate_training_events": 1024,
        "parent_training_events": 512,
        "distinct_training_cases": 512,
        "visits_per_case": 2,
        "first_pass_case_order_sha256": digest_json(candidate_ids[:512]),
        "second_pass_case_order_sha256": digest_json(candidate_ids[512:]),
        "full_case_order_sha256": digest_json(candidate_ids),
        "first_pass_matches_v10": True,
        "deterministic_two_pass_order_matches_config_seed": True,
        "all_training_metrics_finite": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not args.output.exists()

    import torch

    assert not torch.cuda.is_initialized()
    root = args.root.resolve()
    campaign = root / "campaign-v11"
    parent = root / "campaign-v10"
    source = root / "src-v10"
    config = read(campaign / "config.json")
    parent_config = read(parent / "config.json")
    done = read(campaign / "train/DONE.json")
    parent_done = read(parent / "train/DONE.json")
    manifest_path = source / "deployment-manifest.json"
    manifest = read(manifest_path)
    assert sha(Path(__file__)) == manifest["files"][Path(__file__).name]
    assert config["steps"] == 1024 and parent_config["steps"] == 512
    assert config["rank"] == parent_config["rank"] == 64
    assert config["lr"] == parent_config["lr"] == 7.5e-6
    assert config["mapper_training_policy"] == parent_config["mapper_training_policy"] == POLICY
    assert config["seed"] == parent_config["seed"]

    policy_hashes = {}
    for stage in ("smoke", "train"):
        path = campaign / stage / "training-policy.json"
        policy = read(path)
        policy_hashes[stage] = sha(path)
        assert read(campaign / stage / "DONE.json")["training_policy_sha256"] == sha(path)
        assert policy == {
            "schema_version": "scale72-mapper-training-policy/v1",
            "stage": stage,
            "config_sha256": sha(campaign / "config.json"),
            **POLICY,
            "parameter_counts": PARAMETER_COUNTS,
            "total_parameters": sum(PARAMETER_COUNTS.values()),
            "trainable_parameter_count": PARAMETER_COUNTS["down"] + PARAMETER_COUNTS["up"],
            "frozen_parameter_count": PARAMETER_COUNTS["weight"] + PARAMETER_COUNTS["bias"],
            "optimizer_parameter_count": PARAMETER_COUNTS["down"] + PARAMETER_COUNTS["up"],
        }

    expected_names = {f"step-{step:05d}.pt" for step in STEPS}
    assert set(done["checkpoint_sha256"]) == expected_names
    parent_names = {"step-00000.pt", "step-00512.pt"}
    assert parent_names <= set(parent_done["checkpoint_sha256"])
    parent_hashes = {}
    for name in sorted(parent_names):
        path = parent / "train/checkpoints" / name
        parent_hashes[name] = sha(path)
        assert parent_hashes[name] == parent_done["checkpoint_sha256"][name]

    zero_path = campaign / "train/checkpoints/step-00000.pt"
    zero_payload = torch.load(zero_path, map_location="cpu", weights_only=True, mmap=True)
    reference = zero_payload["state_dict"]
    parent_zero = torch.load(
        parent / "train/checkpoints/step-00000.pt",
        map_location="cpu", weights_only=True, mmap=True,
    )
    assert_all_state_equal(reference, parent_zero["state_dict"])
    del parent_zero

    checkpoint_hashes = {}
    reports = []
    step512_matches_parent = False
    for step in STEPS:
        path = campaign / "train/checkpoints" / f"step-{step:05d}.pt"
        actual = sha(path)
        assert actual == done["checkpoint_sha256"][path.name]
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        assert payload["step"] == step and payload["rank"] == 64
        assert payload["config"] == config and payload["alignment"] == "overlap"
        assert payload["source"] == config["source"] and payload["target"] == config["target"]
        reports.append(compare_checkpoint(reference, payload["state_dict"], step=step))
        if step == 512:
            parent_512 = torch.load(
                parent / "train/checkpoints/step-00512.pt",
                map_location="cpu", weights_only=True, mmap=True,
            )
            assert_all_state_equal(payload["state_dict"], parent_512["state_dict"])
            step512_matches_parent = True
            del parent_512
        checkpoint_hashes[path.name] = actual
        if step:
            del payload
    assert step512_matches_parent

    training_order = verify_training_order(
        jsonl(campaign / "events.jsonl"),
        jsonl(parent / "events.jsonl"),
        read(campaign / "data/train.json"),
        int(config["seed"]),
    )
    assert not torch.cuda.is_initialized()
    result = {
        "schema_version": "scale72-residual-two-pass-checkpoint-proof/v1",
        "validation_passed": True,
        "cpu_only": True,
        "campaign": campaign.name,
        "parent_campaign": parent.name,
        "training_updates": 1024,
        "checkpoint_steps": list(STEPS),
        "step0_matches_v10_all_state": True,
        "step512_matches_v10_all_state": True,
        "first_pass_case_order_matches_v10": True,
        "each_training_case_visited_twice": True,
        "frozen_state_bit_identical_all_checkpoints": True,
        "all_floating_state_finite": True,
        "checkpoint_payloads_remain_in_place": True,
        "models_captures_or_evaluation_loaded": False,
        "frozen_fields": list(FROZEN),
        "parameter_counts": PARAMETER_COUNTS,
        "checkpoint_sha256": checkpoint_hashes,
        "parent_checkpoint_sha256": parent_hashes,
        "config_sha256": sha(campaign / "config.json"),
        "train_done_sha256": sha(campaign / "train/DONE.json"),
        "parent_train_done_sha256": sha(parent / "train/DONE.json"),
        "training_policy_sha256": policy_hashes,
        "source_manifest_sha256": sha(manifest_path),
        "script_sha256": sha(Path(__file__)),
        "checkpoints": reports,
        "training_order": training_order,
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"validation_passed": True, "sha256": sha(args.output)}))


if __name__ == "__main__":
    main()
