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
CONTROLLER_SHA: str | None = "c0e2fad09f6c9bdf7c9e972177ed57540d6b354318741cd31adccbb9425c777d"
TEST_SHA: str | None = "4639e3907ff7db4e2ddacf044c35553b3492db0be9c4c746f052ea41cbce5cf6"
CONFIG_SHA: str | None = "c0bb35a35f8381da785e57212bd4224785a653cb4854add8751ae2791c90eb69"
TEMPLATE_SHA: str | None = "2cddcfc43612d9c2c68b69555fa4b49f04a670c11f8b0929dfefa1046bcf5606"
APPROVAL_SHA = "ceac5b09a090b88fbd00aa9b0cc268506f94d43dd5bca3adb542164ed207bb1d"


def digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def make_payload() -> dict:
    if any(not isinstance(pin,str) or len(pin)!=64 for pin in (CONTROLLER_SHA,TEST_SHA,CONFIG_SHA,TEMPLATE_SHA)):
        raise ValueError("freeze actual reviewed source/config/template pins before deployment")
    template = json.loads((LOCAL / "training-template-v8-deployment.json").read_bytes())
    assert template["namespace"] == "training-template-v8"
    assert template["source_manifest_sha256"] == TEMPLATE_SHA
    assert digest(template["files"]["source-manifest.json"].encode()) == TEMPLATE_SHA
    manifest = json.loads(template["files"]["source-manifest.json"])
    assert set(template["files"]) == set(manifest["files"]) | {"source-manifest.json"}
    for name, expected in manifest["files"].items():
        assert digest(template["files"][name].encode()) == expected
    controller_files = {}
    for name, expected in {
        "pending_training_controller_v4.py": CONTROLLER_SHA,
        "test_pending_training_controller_v4.py": TEST_SHA,
    }.items():
        body = (LOCAL / name).read_bytes()
        assert digest(body) == expected
        controller_files[name] = body.decode()
    controller_manifest = {"version": "pending-training-controller-src-v4", "files": {
        name: digest(body.encode()) for name, body in sorted(controller_files.items())}}
    controller_files["source-manifest.json"] = json.dumps(
        controller_manifest, indent=2, sort_keys=True) + "\n"
    config = (LOCAL / "pending-training-deployment-config-v4.json").read_bytes()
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
assert not pathlib.Path('/proc/61435').exists()
assert sha(r/'pending-training-controller-v2/FAILED.json')=='ba816e6582d04ff1eb9f3913e09542c2f52b4c36fa48365a84796d849134de8d'
assert json.loads((r/'pending-training-controller-v2/FAILED.json').read_bytes())['gpu_launch_receipt_exists'] is False
assert sha(r/'public-capacity-preflight-failure-v8.json')=='8c8e3cdab221d06970e1b08ccfa47f30568c1f9c2af157c676aba75a67ea63af'
assert not (r/'public-capacity-launch-v8.json').exists()
assert not (r/'mapper-training-launch-v2.json').exists()
config = json.loads(p["config"])
assert sha(r/'vjp-qualification-v1/DONE.json')==config['vjp_qualification_done_sha256']
assert config['capacity_root']==str(r/'public-capacity-v9')
assert not (r/'public-capacity-v9/FAILED.json').exists()
assert sha(r/'public-capacity-v9/DONE.json') == '5d22874980e636fab8c9f78c1bbad218144972f6e7d41af088a0c3ed7108c21b'
assert config['capacity_done_sha256'] == sha(r/'public-capacity-v9/DONE.json')
assert all(not pathlib.Path(f'/proc/{pid}').exists() for pid in (74559,74564,75365,82501,82506))
assert not (r/'public-capacity-supervisor-v9/FAILED.json').exists()
assert hashlib.sha256(p["config"].encode()).hexdigest() == p["config_sha256"]
assert sha(r / "public-capacity-launch-v9.json") == config["capacity_launch_receipt_sha256"]
assert sha(r / "public-capacity-phases-v9.json") == config["capacity_phase_manifest_sha256"]
assert sha(r / "public-capacity-src-v9/source-manifest.json") == config["capacity_source_manifest_sha256"]
started = json.loads((r/'public-capacity-supervisor-v9/public-capacity-started.json').read_bytes())
assert started['pid'] == config['capacity_worker_pid']
assert json.loads((r/'public-capacity-launch-v9.json').read_bytes())['pid'] == config['capacity_supervisor_pid']
assert sha(r / "selected-parent-v1/TRANSFER-VERIFIED.json") == config["parent_transfer_receipt_sha256"]
template = r / "training-template-v8"
controller_source = r / "pending-training-controller-src-v4"
output = r / "pending-training-controller-v4"
receipt = r / "pending-training-controller-launch-v4.json"
config_path = r / "pending-training-deployment-config-v4.json"
reservation = r / "pending-training-deployment-reserved-v4.json"
log_path = r / "pending-training-controller-v4.log"
for path in (template, controller_source, output, receipt, config_path, reservation, log_path,
             r/"pending-training-template-preflight-v4.json",
             r/"training-src-v8", r/"mapper-training-v4", r/"mapper-training-phases-v4.json",
             r/"mapper-training-supervisor-v4", r/"mapper-training-launch-v4.json",
             r/"mapper-training-supervisor-v4.log"):
    assert not path.exists() and not path.is_symlink(), "Existing namespace: " + str(path)
write_json(reservation, {"started":time.time(), "schema":"pending-training-deployment/v4",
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
assert sha(controller_source/"pending_training_controller_v4.py")==p["controller_sha256"]
spec=importlib.util.spec_from_file_location("controller",controller_source/"pending_training_controller_v4.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.verify_failed_predecessor(r)
module.validate_deployment_config(config_path,root=r,output=output,template=template,
    template_manifest_sha256=p["template"]["source_manifest_sha256"],
    capacity_launch_receipt_sha256=config["capacity_launch_receipt_sha256"])
# Import the complete unresolved template on the actual CPU host before queuing.
preflight_env={**os.environ,"CUDA_VISIBLE_DEVICES":"","USE_TF":"0","USE_FLAX":"0",
 "PYTHONDONTWRITEBYTECODE":"1","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
 "PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True",
 "PYTHONPATH":str(template)+os.pathsep+str(template/"research")}
preflight_code = """
import json,pathlib,sys
import run_training_v8 as t
import verify_training_capacity_v4 as v
assert v.CAPACITY_DONE_SHA256 is None
config=json.loads(pathlib.Path(sys.argv[1]).read_bytes())
a=config['preparation_arguments']
t.verify_runtime_versions()
t.verify_execution_policy(before_cuda=True)
t.verify_preparation(preparation=pathlib.Path(a['preparation']),audit=pathlib.Path(a['audit']),
 expected_auditor_sha256=a['expected-auditor-sha256'],public_manifest=pathlib.Path(a['public-manifest']),
 preparer_path=pathlib.Path(a['preparer']),source_manifest=pathlib.Path(a['source-manifest']),
 selection_path=pathlib.Path(a['selection']),selection_done=pathlib.Path(a['selection-done']),
 selection_reservation=pathlib.Path(a['selection-reservation']),selector_source=pathlib.Path(a['selector-source']))
import run_public_capacity_v9 as c
assert len(c.source_index()) == 38
assert not t.torch.cuda.is_initialized()
print('worker-order-unresolved-template-admission-ok')
"""
checked=subprocess.run([str(r/"runtime-v3/bin/python"),"-c",preflight_code,str(config_path)],cwd=template,
 env=preflight_env,capture_output=True,text=True,timeout=900)
write_json(r/"pending-training-template-preflight-v4.json",{"exit_code":checked.returncode,
 "stdout":checked.stdout,"stderr":checked.stderr,"template_manifest_sha256":p["template"]["source_manifest_sha256"],
 "cuda_visible_devices":"","scientific_cases_read":False,"capacity_done_literal_unresolved":True,
 "actual_capacity_done_sha256":config['capacity_done_sha256'],"preparation_before_capacity_import":True})
assert checked.returncode==0,checked.stderr
command=[str(r/"runtime-v3/bin/python"),str(controller_source/"pending_training_controller_v4.py"),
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
value={"schema":"pending-training-controller-launch/v4","pid":child.pid,"started":started,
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
    receipt = LOCAL / "pending-training-controller-launch-v4.json"
    body = (json.dumps(proof["launch"], sort_keys=True, indent=2) + "\n").encode()
    assert digest(body) == proof["launch_sha256"]
    with receipt.open("xb") as stream:
        stream.write(body)
    print(json.dumps(proof, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
