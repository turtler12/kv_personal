#!/usr/bin/env python3
"""Build a public-source-only, eight-update direct GPU launch bundle."""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = "/home/ubuntu/cross-family-long-context-training-20261009"
SCHEMA = "direct-long-context-training-deployment/v5"
SOURCE = "training-src-v9"
BUDGETS = (8192, 16384, 32768, 49152, 65536)
TEMPLATE_SHA256 = "2cddcfc43612d9c2c68b69555fa4b49f04a670c11f8b0929dfefa1046bcf5606"
PREVIOUS_CONFIG_SHA256 = "c0bb35a35f8381da785e57212bd4224785a653cb4854add8751ae2791c90eb69"
TRAINER_SHA256 = "9b4751d18acbbb2e974d39e6efda51827e495d64c42b16293f657d082ba05bde"
SUPERVISOR_SHA256 = "ff98ab1b33f5f10673b1950451e18dfbef04ca687323bd3e62fe420bec94feb2"
APPROVAL_SHA256 = "178d44a34b3481b39a388af33eb75166b8e60672043d0453396c5f6d417e8677"
CAPACITY_DONE_SHA256 = "5d22874980e636fab8c9f78c1bbad218144972f6e7d41af088a0c3ed7108c21b"
VERIFIER_SHA256 = "4357192694bd133ed603dfe2313802366ec918cfe6678d50e545d298e1477768"
VERIFIER_RESOLVED_SHA256 = "3509347f40b0491ba14153b0a74dd60ec1a203745d439a50bd1c48ff8ba0babe"
MACHINE_SHA256 = "897db150b007660a26b6bb3b8820c1ba7773755bbcdbe5bd90fd8306b63a8718"
STOP_SHA256 = {
    "user-cpu-stop-v4.json": "f45d6c0ae79683ba0ba738b9158d70c344ed7f0b58a14887a8b7f964e7642cab",
    "pending-training-controller-launch-v4.json": "c60e908d8b27ebe1dee13ca9a2e3f9b9f448a5b7f47fe2c728aa3bf6b929646b",
    "pending-training-controller-v4/FAILED.json": "cc8407dc77d610cb0e8a631126078ff93fb87ee0ea423477fa1682644ea42886",
    "pending-training-controller-v4/SOURCE-RESOLVED.json": "c91231951d7accaf7b8e09e5873944b4df41baea5320fc049fba9a406a7397aa",
    "pending-training-controller-v4/CAPACITY-TERMINAL.json": "46d0ec856cfed1bcd3e83f0e71f70a3bd024f52d837ffafb53c7cf405c9348f8",
    "pending-training-controller-v4/FAILED-PREDECESSOR.json": "b0e546adfc62374d109c7d801e44f830b66d47ac33bc414ef05c7915c4133068",
    "pending-training-template-preflight-v4.json": "dc89328f3d3a1e1d51681867195e0da4ab183a8604c42eeaaa619823279c0645",
    "pending-training-deployment-reserved-v4.json": "804cefbd3165c15b15234e5d53725cbed0a8448ef1a9cacc0b3fc6067f5063ff",
    "training-src-v8/source-manifest.json": "3d106e845b32af5c8488b58385b95cb6554b19476dd64f7dab93c829276c82a4",
}
CAPACITY_METADATA_SHA256 = {
    "public-capacity-v9/DONE.json": CAPACITY_DONE_SHA256,
    "public-capacity-src-v9/source-manifest.json": "dacaa9ec955980e9f347eb4e8feb8100fe1944b18f5fa471403cc568a35f2858",
    "public-capacity-launch-v9.json": "e9c4919adc184ec85b76acd0220d03e52a619d53e5c23156f2cfebc07fca78d9",
    "public-capacity-phases-v9.json": "f1e8e2eb868cfa4204ad2bc4ab1f4fe6a1b97570fa3ff47bf4e4c0a46ae5e4b9",
    "canonical-qualification-v3/DONE.json": "d13f7b00a96dd3f2c1e31e58541c45a8d98b47886d6a58e4e711d62ffeced644",
    "vjp-qualification-v1/DONE.json": "51a0d94b03057ca116294aed3acd99c8714fb988483d7adf45742e30c709e064",
    "selected-parent-v1/TRANSFER-VERIFIED.json": "1b8aea76771de1ff768dee038f5cc55cd33b0ffb1444c0fdebc6f7ada4b441ac",
    "selected-parent-v1/USER-APPROVAL.json": "ceac5b09a090b88fbd00aa9b0cc268506f94d43dd5bca3adb542164ed207bb1d",
    "pending-training-deployment-config-v4.json": PREVIOUS_CONFIG_SHA256,
}


def digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def canonical(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def safe_name(name: str) -> None:
    path = PurePosixPath(name)
    require(not path.is_absolute() and str(path) == name and ".." not in path.parts
            and path.suffix in {".py", ".json", ".md"}, "unsafe public source path")


def resolve_verifier(text: str) -> str:
    require(digest(text.encode()) == VERIFIER_SHA256, "unresolved verifier bytes differ")
    tree = ast.parse(text)
    matches = [node for node in tree.body if isinstance(node, ast.AnnAssign)
               and isinstance(node.target, ast.Name) and node.target.id == "CAPACITY_DONE_SHA256"]
    require(len(matches) == 1 and isinstance(matches[0].value, ast.Constant)
            and matches[0].value.value is None, "verifier requires exactly one unresolved DONE literal")
    sentinel = "CAPACITY_DONE_SHA256: str | None = None"
    require(text.count(sentinel) == 1, "capacity literal text differs")
    result = text.replace(sentinel, f'CAPACITY_DONE_SHA256: str | None = "{CAPACITY_DONE_SHA256}"')
    patched = ast.parse(result)
    for node in patched.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.target.id == "CAPACITY_DONE_SHA256":
            node.value = ast.Constant(value=None)
    require(ast.dump(tree, include_attributes=False) == ast.dump(patched, include_attributes=False),
            "capacity resolution changed more than its single literal")
    require(digest(result.encode()) == VERIFIER_RESOLVED_SHA256, "resolved verifier bytes differ")
    return result


def config_for(previous: dict[str, Any], source_sha: str) -> dict[str, Any]:
    require(previous["schema"] == "pending-long-context-training-deployment/v4"
            and previous["template_manifest_sha256"] == TEMPLATE_SHA256
            and previous["capacity_done_sha256"] == CAPACITY_DONE_SHA256, "previous config differs")
    phases = copy.deepcopy(previous["phases"])
    require(len(phases) == 10, "all five smoke and five train phases required")
    for index, phase in enumerate(phases):
        mode, budget = ("smoke" if index < 5 else "train"), BUDGETS[index % 5]
        name = f"{mode}-{budget:05d}"
        command = phase["command"]
        require(phase["name"] == name and command[:2] == [f"{ROOT}/runtime-v3/bin/python",
                f"{ROOT}/training-src-v8/run_training_v8.py"], "previous phase command differs")
        require(command.count("--output") == 1 and command[command.index("--output") + 1]
                == f"{ROOT}/mapper-training-v4/{name}", "previous output differs")
        command[1] = f"{ROOT}/{SOURCE}/run_training_v9.py"
        command[command.index("--output") + 1] = f"{ROOT}/mapper-training-v5/{name}"
    return {
        "schema": SCHEMA, "root": ROOT, "machine_sha256": MACHINE_SHA256,
        "source": f"{ROOT}/{SOURCE}", "source_manifest_sha256": source_sha,
        "source_template_manifest_sha256": TEMPLATE_SHA256,
        "previous_deployment_config_sha256": PREVIOUS_CONFIG_SHA256,
        "trainer_sha256": TRAINER_SHA256, "supervisor_sha256": SUPERVISOR_SHA256,
        "capacity_done_sha256": CAPACITY_DONE_SHA256,
        "user_approval_sha256": APPROVAL_SHA256, "stopped_predecessor_sha256": STOP_SHA256,
        "existing_evidence_sha256": CAPACITY_METADATA_SHA256,
        "preparation_arguments": previous["preparation_arguments"],
        "phases": phases, "training_output": f"{ROOT}/mapper-training-v5",
        "training_supervisor": f"{ROOT}/mapper-training-supervisor-v5",
        "training_phase_manifest": f"{ROOT}/mapper-training-phases-v5.json",
        "training_launch_receipt": f"{ROOT}/mapper-training-launch-v5.json",
        "updates_per_train_arm": 8, "updates_per_smoke_arm": 1,
        "prepared_training_bases": 64, "selection": "first_8_of_64_in_prepared_file_order",
        "execution_policy": {"allocator": "expandable_segments:True",
            "bf16_reduced_precision_reduction": True, "separate_cpu_only_job": False,
            "worker_startup_verification_retained": True, "leases": 9},
        "successful_preflight_reused_from": "pending-training-template-preflight-v4.json",
        "successor_full_preflight_performed": False,
    }


def validate_payload(payload: dict[str, Any], donor_files: dict[str, str], previous: dict[str, Any]) -> None:
    require(payload["schema"] == SCHEMA and payload["root"] == ROOT, "payload identity differs")
    files = payload["files"]
    manifest = json.loads(files["source-manifest.json"])
    require(digest(donor_files["source-manifest.json"].encode()) == TEMPLATE_SHA256,
            "donor template manifest differs")
    donor_manifest = json.loads(donor_files["source-manifest.json"])
    require(donor_manifest["version"] == "training-template-v8"
            and set(donor_files) == set(donor_manifest["files"]) | {"source-manifest.json"},
            "donor inventory differs")
    require(set(files) == set(donor_files) | {"run_training_v9.py"}, "source additions differ")
    for name, expected in donor_manifest["files"].items():
        safe_name(name)
        require(digest(donor_files[name].encode()) == expected, "donor bytes differ")
        expected_text = resolve_verifier(donor_files[name]) if name == "verify_training_capacity_v4.py" else donor_files[name]
        require(files[name] == expected_text, f"source donor changed: {name}")
    require(digest(files["run_training_v9.py"].encode()) == TRAINER_SHA256
            and digest(files["gpu_lease_supervisor.py"].encode()) == SUPERVISOR_SHA256, "worker source differs")
    expected_manifest = {"version": "training-src-v9-resolved", "template_manifest_sha256": TEMPLATE_SHA256,
        "capacity_done_sha256": CAPACITY_DONE_SHA256,
        "files": {name: digest(body.encode()) for name, body in sorted(files.items()) if name != "source-manifest.json"}}
    require(manifest == expected_manifest and files["source-manifest.json"] == canonical(expected_manifest),
            "resolved source manifest differs")
    for name, body in files.items():
        safe_name(name)
        if name.endswith(".py"):
            ast.parse(body, filename=name)
    source_sha = digest(files["source-manifest.json"].encode())
    config = config_for(previous, source_sha)
    require(payload["config"] == canonical(config) and payload["config_sha256"] == digest(payload["config"].encode()),
            "new configuration differs from exact predecessor transformation")
    require(digest(payload["approval"].encode()) == APPROVAL_SHA256, "eight-update approval differs")
    require(payload["source_manifest_sha256"] == source_sha, "source digest differs")
    resolution = {"schema": SCHEMA, "template_manifest_sha256": TEMPLATE_SHA256,
        "resolved_manifest_sha256": source_sha, "capacity_done_sha256": CAPACITY_DONE_SHA256,
        "files": len(manifest["files"]), "added_files_sha256": {"run_training_v9.py": TRAINER_SHA256},
        "capacity_verifier_ast_only_literal_change": True,
        "capacity_verifier": {"template_sha256": VERIFIER_SHA256, "resolved_sha256": VERIFIER_RESOLVED_SHA256},
        "donor_files_preserved_except_capacity_literal": True}
    require(payload["source_resolution"] == canonical(resolution), "source resolution proof differs")


def build_payload() -> dict[str, Any]:
    template = json.loads((HERE / "training-template-v8-deployment.json").read_bytes())
    previous_bytes = (HERE / "pending-training-deployment-config-v4.json").read_bytes()
    require(digest(previous_bytes) == PREVIOUS_CONFIG_SHA256, "previous deployment config bytes differ")
    previous = json.loads(previous_bytes)
    require(template["namespace"] == "training-template-v8" and template["root"] == ROOT,
            "template identity differs")
    donor = template["files"]
    files = dict(donor)
    files["run_training_v9.py"] = (HERE / "run_training_v9.py").read_text()
    files["verify_training_capacity_v4.py"] = resolve_verifier(files["verify_training_capacity_v4.py"])
    manifest = {"version": "training-src-v9-resolved", "template_manifest_sha256": TEMPLATE_SHA256,
        "capacity_done_sha256": CAPACITY_DONE_SHA256,
        "files": {name: digest(body.encode()) for name, body in sorted(files.items()) if name != "source-manifest.json"}}
    files["source-manifest.json"] = canonical(manifest)
    source_sha = digest(files["source-manifest.json"].encode())
    config = canonical(config_for(previous, source_sha))
    resolution = {"schema": SCHEMA, "template_manifest_sha256": TEMPLATE_SHA256,
        "resolved_manifest_sha256": source_sha, "capacity_done_sha256": CAPACITY_DONE_SHA256,
        "files": len(manifest["files"]), "added_files_sha256": {"run_training_v9.py": TRAINER_SHA256},
        "capacity_verifier_ast_only_literal_change": True,
        "capacity_verifier": {"template_sha256": VERIFIER_SHA256, "resolved_sha256": VERIFIER_RESOLVED_SHA256},
        "donor_files_preserved_except_capacity_literal": True}
    payload = {"schema": SCHEMA, "root": ROOT, "files": files,
        "source_manifest_sha256": source_sha, "source_resolution": canonical(resolution),
        "config": config, "config_sha256": digest(config.encode()),
        "approval": (HERE / "user-eight-update-approval-v1.json").read_text()}
    validate_payload(payload, donor, previous)
    # Only already-retrieved metadata is consulted; no preparation cases or tensors.
    for name, expected in STOP_SHA256.items():
        require(digest((HERE / "training-v4-user-stop-evidence-v1" / name).read_bytes()) == expected,
                "stopped predecessor local evidence differs")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = build_payload()
    with args.output.open("xb") as stream:
        stream.write(canonical(payload).encode())
    args.output.chmod(0o400)
    print(canonical({"payload_sha256": digest(args.output.read_bytes()),
        "source_manifest_sha256": payload["source_manifest_sha256"], "config_sha256": payload["config_sha256"]}))


if __name__ == "__main__":
    main()
