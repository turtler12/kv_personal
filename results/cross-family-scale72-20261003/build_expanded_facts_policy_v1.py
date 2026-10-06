"""Build the single prospective expanded-facts policy from frozen local metadata."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PRIVATE_PREPARATION = {"schedule.json", "record-order-augmentations.json", "hardest-color-negatives.json"}


def contract(here: Path) -> Any:
    spec = importlib.util.spec_from_file_location("_expanded_facts_policy_contract", here / "prepare_expanded_facts_v1.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("preparation policy contract unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_policy(here: Path = HERE) -> dict[str, Any]:
    module = contract(here)
    evidence = here / "remote-evidence"
    # Original-host private files are not collected to build this policy. Their
    # digests are taken from the exact pinned completed preparation receipt.
    done_path = evidence / "hardest-record-color-v1/prepare/DONE.json"
    module.require(module.sha(done_path) == module.INPUT_SHA256["hardest-record-color-v1/prepare/DONE.json"],
                   "predecessor preparation receipt differs")
    done = module.read(done_path)
    for relative, expected in module.INPUT_SHA256.items():
        name = Path(relative).name
        if name in PRIVATE_PREPARATION:
            key = name.removesuffix(".json").replace("-", "_") + "_sha256"
            module.require(done.get(key) == expected, "private predecessor digest differs")
            continue
        alternate = {
            "src-v10/deployment-manifest.json": "deployment-manifest-v10.json",
            "hardest-record-color-src-v1/deployment-manifest.json": "deployment-manifest-hardest-record-color-v1.json",
            "hardest-record-color-src-v1/policy.json": "hardest-record-color-policy-v1.json",
            "expanded-facts-src-v1/independent-early-layer-validation.json": "independent-early-layer-validation.json",
        }.get(relative)
        path = here / alternate if alternate else evidence / relative
        module.require(module.sha(path) == expected, "frozen local evidence differs: " + relative)
    predecessor = module.read(evidence / "hardest-record-color-v1/config.json")
    source_hashes = {name: module.sha(here / name) for name in module.SOURCE_FILES if name != "policy.json"}
    module.require(source_hashes["dev-next-iteration-analysis-v15.md"] == module.PLAN_SHA256,
                   "prospective plan changed")
    module.require(source_hashes["independent-early-layer-validation.json"] == module.INPUT_SHA256[
        "expanded-facts-src-v1/independent-early-layer-validation.json"], "bundled diagnostic proof differs")
    hard = module.read(evidence / "hardest-record-color-evaluation-v1/independent-development-validation.json")
    early = module.read(here / "independent-early-layer-validation.json")
    module.require(hard.get("protocol_valid") is True and hard.get("scientific_acceptance_passed") is False
                   and early.get("protocol_valid") is True and early.get("rows_checked") == 2816
                   and early.get("scientific_acceptance_evaluated") is False,
                   "completed canonical audit admission differs")
    return module.policy_contract(source_hashes, predecessor)


def main() -> None:
    policy = build_policy()
    path = HERE / "expanded-facts-policy-v1.json"
    module = contract(HERE)
    module.write_exclusive(path, policy)
    print(json.dumps({"policy_sha256": module.sha(path), "plan_sha256": policy["plan_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
