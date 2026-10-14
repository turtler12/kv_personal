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
CONTROLLER_SHA: str | None = "c53b4683da6670fb8fe68889c5b9eb6873611da4cf7af77b96fa7575c2808bbb"
TEST_SHA: str | None = "f31fce1c5135352dc161348806d34461483974e82df1cb0abffcc37e7c651d23"
CONFIG_SHA: str | None = "6e8e618a5a6ef247239617552c31a0120a4fc26beee1720d05a841615480e094"
TEMPLATE_SHA: str | None = "8d0f8eb2d7ad1563fdbd6847ca5827738b2ea97c2c28a1383604847f1f9ff77f"
APPROVAL_SHA = "ceac5b09a090b88fbd00aa9b0cc268506f94d43dd5bca3adb542164ed207bb1d"


def digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def make_payload() -> dict:
    if any(not isinstance(pin,str) or len(pin)!=64 for pin in (CONTROLLER_SHA,TEST_SHA,CONFIG_SHA,TEMPLATE_SHA)):
        raise ValueError("freeze actual reviewed source/config/template pins before deployment")
    template = json.loads((LOCAL / "training-template-v6-deployment.json").read_bytes())
    assert template["namespace"] == "training-template-v6"
    assert template["source_manifest_sha256"] == TEMPLATE_SHA
    assert digest(template["files"]["source-manifest.json"].encode()) == TEMPLATE_SHA
    manifest = json.loads(template["files"]["source-manifest.json"])
    assert set(template["files"]) == set(manifest["files"]) | {"source-manifest.json"}
    for name, expected in manifest["files"].items():
        assert digest(template["files"][name].encode()) == expected
    controller_files = {}
    for name, expected in {
        "pending_training_controller_v2.py": CONTROLLER_SHA,
        "test_pending_training_controller_v2.py": TEST_SHA,
    }.items():
        body = (LOCAL / name).read_bytes()
        assert digest(body) == expected
        controller_files[name] = body.decode()
    controller_manifest = {"version": "pending-training-controller-src-v2", "files": {
        name: digest(body.encode()) for name, body in sorted(controller_files.items())}}
    controller_files["source-manifest.json"] = json.dumps(
        controller_manifest, indent=2, sort_keys=True) + "\n"
    config = (LOCAL / "pending-training-deployment-config-v2.json").read_bytes()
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
# Failed original controller must be preserved and cannot have launched training.
assert not pathlib.Path('/proc/53524').exists()
assert sha(r/'pending-training-controller-v1/FAILED.json')=='867fed71c36977f8d07aa1c0c97cbe75aa8cc1815cacf215cd383b4f5ea45c70'
assert json.loads((r/'pending-training-controller-v1/FAILED.json').read_bytes())['gpu_launch_receipt_exists'] is False
config = json.loads(p["config"])
assert config['capacity_root']==str(r/'public-capacity-v7')
assert not (r/'public-capacity-v7/FAILED.json').exists()
assert not (r/'public-capacity-supervisor-v7/FAILED.json').exists()
assert hashlib.sha256(p["config"].encode()).hexdigest() == p["config_sha256"]
assert sha(r / "public-capacity-launch-v7.json") == config["capacity_launch_receipt_sha256"]
assert sha(r / "public-capacity-phases-v7.json") == config["capacity_phase_manifest_sha256"]
assert sha(r / "public-capacity-src-v7/source-manifest.json") == config["capacity_source_manifest_sha256"]
started = json.loads((r/'public-capacity-supervisor-v7/public-capacity-started.json').read_bytes())
assert started['pid'] == config['capacity_worker_pid']
assert json.loads((r/'public-capacity-launch-v7.json').read_bytes())['pid'] == config['capacity_supervisor_pid']
assert sha(r / "selected-parent-v1/TRANSFER-VERIFIED.json") == config["parent_transfer_receipt_sha256"]
template = r / "training-template-v6"
controller_source = r / "pending-training-controller-src-v2"
output = r / "pending-training-controller-v2"
receipt = r / "pending-training-controller-launch-v2.json"
config_path = r / "pending-training-deployment-config-v2.json"
reservation = r / "pending-training-deployment-reserved-v2.json"
log_path = r / "pending-training-controller-v2.log"
for path in (template, controller_source, output, receipt, config_path, reservation, log_path,
             r/"training-src-v6", r/"mapper-training-v2", r/"mapper-training-phases-v2.json",
             r/"mapper-training-supervisor-v2", r/"mapper-training-launch-v2.json",
             r/"mapper-training-supervisor-v2.log"):
    assert not path.exists() and not path.is_symlink(), "Existing namespace: " + str(path)
write_json(reservation, {"started":time.time(), "schema":"pending-training-deployment/v2",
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
assert sha(controller_source/"pending_training_controller_v2.py")==p["controller_sha256"]
spec=importlib.util.spec_from_file_location("controller",controller_source/"pending_training_controller_v2.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.validate_deployment_config(config_path,root=r,output=output,template=template,
    template_manifest_sha256=p["template"]["source_manifest_sha256"],
    capacity_launch_receipt_sha256=config["capacity_launch_receipt_sha256"])
command=[str(r/"runtime-v3/bin/python"),str(controller_source/"pending_training_controller_v2.py"),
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
value={"schema":"pending-training-controller-launch/v2","pid":child.pid,"started":started,
    "command":command,"controller_sha256":p["controller_sha256"],
    "controller_manifest_sha256":p["controller_manifest_sha256"],
    "template_manifest_sha256":p["template"]["source_manifest_sha256"],
    "deployment_config_sha256":p["config_sha256"],"approval_sha256":p["approval_sha256"],
    "one_attempt_only":True,"capacity_supervisor_pid":config["capacity_supervisor_pid"],"capacity_worker_pid":config["capacity_worker_pid"],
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
    receipt = LOCAL / "pending-training-controller-launch-v2.json"
    body = (json.dumps(proof["launch"], sort_keys=True, indent=2) + "\n").encode()
    assert digest(body) == proof["launch_sha256"]
    with receipt.open("xb") as stream:
        stream.write(body)
    print(json.dumps(proof, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
