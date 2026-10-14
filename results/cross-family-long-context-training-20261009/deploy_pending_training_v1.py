#!/usr/bin/env python3
"""Deploy the approved text-only training queue and launch its CPU controller once."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess


LOCAL = Path(__file__).resolve().parent
HOST = "ubuntu@82.70.210.241"
ROOT = "/home/ubuntu/cross-family-long-context-training-20261009"
CONTROLLER_SHA = "8c9ada2cdbba0f40d841c3476f641f8a71a28047421c86b119d178e33250abdc"
TEST_SHA = "5b8ac21da04bee646343b068e68ce8a5ca26ad5eb656923baa68e3ade277ecd1"
CONFIG_SHA = "9d799237f798d84074d7a2d5b7d97b77a17041ec1016e80184ac971fe2ca23f6"
TEMPLATE_SHA = "2ea393bacf25895b032a4f2fb75573320314f5274e12a09f382ec70c94789878"
APPROVAL_SHA = "ceac5b09a090b88fbd00aa9b0cc268506f94d43dd5bca3adb542164ed207bb1d"


def digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def make_payload() -> dict:
    template = json.loads((LOCAL / "training-template-v5-deployment.json").read_bytes())
    assert template["namespace"] == "training-template-v5"
    assert template["source_manifest_sha256"] == TEMPLATE_SHA
    assert digest(template["files"]["source-manifest.json"].encode()) == TEMPLATE_SHA
    manifest = json.loads(template["files"]["source-manifest.json"])
    assert set(template["files"]) == set(manifest["files"]) | {"source-manifest.json"}
    for name, expected in manifest["files"].items():
        assert digest(template["files"][name].encode()) == expected
    controller_files = {}
    for name, expected in {
        "pending_training_controller_v1.py": CONTROLLER_SHA,
        "test_pending_training_controller_v1.py": TEST_SHA,
    }.items():
        body = (LOCAL / name).read_bytes()
        assert digest(body) == expected
        controller_files[name] = body.decode()
    controller_manifest = {"version": "pending-training-controller-src-v1", "files": {
        name: digest(body.encode()) for name, body in sorted(controller_files.items())}}
    controller_files["source-manifest.json"] = json.dumps(
        controller_manifest, indent=2, sort_keys=True) + "\n"
    config = (LOCAL / "pending-training-deployment-config-v1.json").read_bytes()
    assert digest(config) == CONFIG_SHA
    assert digest((LOCAL / "user-start-all-approval-v1.json").read_bytes()) == APPROVAL_SHA
    return {
        "root": ROOT, "template": template, "controller_files": controller_files,
        "controller_manifest_sha256": digest(controller_files["source-manifest.json"].encode()),
        "controller_sha256": CONTROLLER_SHA, "config": config.decode(),
        "config_sha256": CONFIG_SHA, "approval_sha256": APPROVAL_SHA,
    }


REMOTE_SCRIPT = r'''
import ast, hashlib, importlib.util, json, os, pathlib, subprocess, sys, time
sys.dont_write_bytecode = True
p = json.load(sys.stdin)
r = pathlib.Path(p["root"])
assert str(r) == "/home/ubuntu/cross-family-long-context-training-20261009"
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, body):
    with path.open("xb") as stream: stream.write(body)
    path.chmod(0o400)
def write_json(path, value):
    write(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n").encode())
assert sha(pathlib.Path("/etc/machine-id")) == "897db150b007660a26b6bb3b8820c1ba7773755bbcdbe5bd90fd8306b63a8718"
assert sha(r / "selected-parent-v1/USER-APPROVAL.json") == p["approval_sha256"]
config = json.loads(p["config"])
assert hashlib.sha256(p["config"].encode()).hexdigest() == p["config_sha256"]
assert sha(r / "public-capacity-launch-v3.json") == config["capacity_launch_receipt_sha256"]
assert sha(r / "selected-parent-v1/TRANSFER-VERIFIED.json") == config["parent_transfer_receipt_sha256"]
template = r / "training-template-v5"
controller_source = r / "pending-training-controller-src-v1"
output = r / "pending-training-controller-v1"
receipt = r / "pending-training-controller-launch-v1.json"
config_path = r / "pending-training-deployment-config-v1.json"
reservation = r / "pending-training-deployment-reserved-v1.json"
log_path = r / "pending-training-controller-v1.log"
for path in (template, controller_source, output, receipt, config_path, reservation, log_path,
             r/"training-src-v5", r/"mapper-training-v1", r/"mapper-training-phases-v1.json",
             r/"mapper-training-supervisor-v1", r/"mapper-training-launch-v1.json",
             r/"mapper-training-supervisor-v1.log"):
    assert not path.exists() and not path.is_symlink(), "Existing namespace: " + str(path)
write_json(reservation, {"started":time.time(), "schema":"pending-training-deployment/v1",
    "approval_sha256":p["approval_sha256"], "template_manifest_sha256":p["template"]["source_manifest_sha256"],
    "controller_manifest_sha256":p["controller_manifest_sha256"], "config_sha256":p["config_sha256"],
    "cpu_controller_only_now":True, "gpu_launch_gated_on_complete_capacity_proof":True})
for directory, files, expected in (
    (template,p["template"]["files"],p["template"]["source_manifest_sha256"]),
    (controller_source,p["controller_files"],p["controller_manifest_sha256"])):
    directory.mkdir(mode=0o700)
    for name, body in files.items():
        relative=pathlib.Path(name)
        assert not relative.is_absolute() and ".." not in relative.parts
        if name.endswith(".py"): ast.parse(body, filename=name)
        target=directory/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        write(target,body.encode())
    assert sha(directory/"source-manifest.json")==expected
    manifest=json.loads((directory/"source-manifest.json").read_bytes())
    for name,expected_file in manifest["files"].items(): assert sha(directory/name)==expected_file
write(config_path,p["config"].encode())
assert sha(controller_source/"pending_training_controller_v1.py")==p["controller_sha256"]
spec=importlib.util.spec_from_file_location("controller",controller_source/"pending_training_controller_v1.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.validate_deployment_config(config_path,root=r,output=output,template=template,
    template_manifest_sha256=p["template"]["source_manifest_sha256"],
    capacity_launch_receipt_sha256=config["capacity_launch_receipt_sha256"])
command=[str(r/"runtime-v3/bin/python"),str(controller_source/"pending_training_controller_v1.py"),
    "--root",str(r),"--output",str(output),"--template",str(template),
    "--template-manifest-sha256",p["template"]["source_manifest_sha256"],
    "--capacity-launch-receipt-sha256",config["capacity_launch_receipt_sha256"],
    "--deployment-config",str(config_path)]
env={**os.environ,"CUDA_VISIBLE_DEVICES":"","USE_TF":"0","USE_FLAX":"0",
     "PYTHONDONTWRITEBYTECODE":"1","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
started=time.time()
with log_path.open("xb") as log:
    child=subprocess.Popen(command,cwd=controller_source,env=env,stdin=subprocess.DEVNULL,
        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
value={"schema":"pending-training-controller-launch/v1","pid":child.pid,"started":started,
    "command":command,"controller_sha256":p["controller_sha256"],
    "controller_manifest_sha256":p["controller_manifest_sha256"],
    "template_manifest_sha256":p["template"]["source_manifest_sha256"],
    "deployment_config_sha256":p["config_sha256"],"approval_sha256":p["approval_sha256"],
    "one_attempt_only":True,"capacity_supervisor_pid":52258,"capacity_worker_pid":52263,
    "waiting_controller_cuda_visible_devices":"","training_phases":10}
write_json(receipt,value)
print(json.dumps({"launch":value,"launch_sha256":sha(receipt)},sort_keys=True),flush=True)
'''


def main() -> None:
    payload = make_payload()
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", HOST,
               "python3 -c " + shlex.quote(REMOTE_SCRIPT)]
    result = subprocess.run(command, input=json.dumps(payload).encode(), capture_output=True,
                            check=False)
    if result.returncode:
        print(result.stdout.decode())
        print(result.stderr.decode())
        raise SystemExit(result.returncode)
    proof = json.loads(result.stdout)
    receipt = LOCAL / "pending-training-controller-launch-v1.json"
    body = (json.dumps(proof["launch"], sort_keys=True, indent=2) + "\n").encode()
    assert digest(body) == proof["launch_sha256"]
    with receipt.open("xb") as stream:
        stream.write(body)
    print(json.dumps(proof, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
