#!/usr/bin/env python3
"""Collect the completed seed-44 run from host165 into host213 exactly once.

This utility is a finite collector. It never launches, stops, or repairs a GPU
job. It waits up to 24 hours for the already-launched source job, transfers the
completed run through fixed local and remote staging directories, verifies every
regular file and the final checkpoint, and only then installs the canonical run
and writes the aggregate prerequisite receipt.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback
from typing import Any


SOURCE = "ubuntu@68.209.73.165"
DESTINATION = "ubuntu@68.209.74.213"
SOURCE_HOST = "68.209.73.165"
DESTINATION_HOST = "68.209.74.213"
ROOT = "/home/ubuntu/kv-paper-replication-20261008"
SOURCE_JOB = f"{ROOT}/jobs/kvlingo-seed44-host165-v001"
SOURCE_PIPELINE_DIR = f"{ROOT}/runs/kvlingo-seed44-host165-v001"
SOURCE_PIPELINE = f"{SOURCE_PIPELINE_DIR}/pipeline.json"
SOURCE_RUN = f"{ROOT}/runs/kvlingo-paper-seed44-v002"
SOURCE_SPEC = f"{ROOT}/specs/kvlingo-seed44-host165-v001.json"
SOURCE_SPEC_SHA256 = "7f65da877c03cbe5d46cc51e1cfe6245adfd7fd17d708d8777e4dd8c98f0bd47"
DATA_SHA256 = "e0d2aa8223ec6e43ca137e81336678ab7d652ade92e23ba2cc3b2823e3889779"
EXPECTED_PIPELINE_COMMAND = [
    f"{ROOT}/runtime-kvlingo/bin/python", "-u",
    f"{ROOT}/kvlingo-src-v005/run_pipeline.py",
    "--spec", SOURCE_SPEC, "--output", SOURCE_PIPELINE_DIR,
]
DESTINATION_ORIGINAL_PIPELINE = f"{ROOT}/runs/kvlingo-paper-gpu0-v002/pipeline.json"
DESTINATION_HANDOFF = f"{ROOT}/kvlingo-reschedule-v001.json"
DESTINATION_RUN = SOURCE_RUN
IMPORT_NAME = "kvlingo-seed44-host165-v001"
DESTINATION_IMPORT = f"{ROOT}/imports/{IMPORT_NAME}"
DESTINATION_STAGING = f"{ROOT}/imports/.{IMPORT_NAME}.staging"
LOCAL_STAGING = Path("/private/tmp/kvlingo-seed44-collect-v001")
DEADLINE_SECONDS = 24 * 60 * 60
POLL_SECONDS = 60

CONNECTION_OPTIONS = [
    "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
    "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
]
SSH_BASE = ["ssh", *CONNECTION_OPTIONS]
SCP_BASE = ["scp", "-p", *CONNECTION_OPTIONS]


REMOTE_READ_STATE = r"""
import json, pathlib, sys
def read(path):
    target = pathlib.Path(path)
    if not target.is_file(): return None
    return json.loads(target.read_text())
print(json.dumps({'job_exit': read(sys.argv[1]), 'pipeline': read(sys.argv[2]),
                  'launch_error': read(sys.argv[3])}, sort_keys=True))
"""

REMOTE_TREE_MANIFEST = r"""
import hashlib, json, pathlib, stat, sys
root = pathlib.Path(sys.argv[1])
if not root.is_dir(): raise RuntimeError('tree is not a directory: ' + str(root))
result = {}
for path in sorted(root.rglob('*')):
    relative = path.relative_to(root).as_posix()
    mode = path.lstat().st_mode
    if stat.S_ISDIR(mode): continue
    if not stat.S_ISREG(mode): raise RuntimeError('non-regular tree member: ' + relative)
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b''): digest.update(chunk)
    result[relative] = {'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}
print(json.dumps(result, sort_keys=True))
"""

REMOTE_CHECKPOINT = r"""
import hashlib, json, pathlib, sys, torch
path = pathlib.Path(sys.argv[1])
payload = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
if torch.cuda.is_initialized(): raise RuntimeError('checkpoint verification initialized CUDA')
metadata = payload.get('metadata', {})
training = payload.get('training', {})
if payload.get('stage') != 'stage2': raise RuntimeError('checkpoint is not stage2')
if training.get('update') != 5000: raise RuntimeError('checkpoint update is not 5000')
if metadata.get('seed') != 44: raise RuntimeError('checkpoint seed is not 44')
if metadata.get('protocol', {}).get('updates') != 5000: raise RuntimeError('protocol update budget is not 5000')
if metadata.get('hashes', {}).get('dataset') != sys.argv[2]: raise RuntimeError('checkpoint dataset identity differs')
validation = metadata.get('validation', {})
if validation.get('split') != 'dev' or validation.get('examples') != 64:
    raise RuntimeError('checkpoint lacks frozen 64-example dev validation')
digest = hashlib.sha256()
with path.open('rb') as handle:
    for chunk in iter(lambda: handle.read(8 << 20), b''): digest.update(chunk)
print(json.dumps({'stage': 'stage2', 'training_update': 5000, 'training_seed': 44,
                  'bytes': path.stat().st_size, 'sha256': digest.hexdigest(),
                  'dataset_sha256': sys.argv[2], 'validation_split': 'dev',
                  'validation_examples': 64, 'cuda_initialized': False}, sort_keys=True))
"""

REMOTE_VERIFY_RUN_ARTIFACTS = r"""
import hashlib, json, pathlib, sys
run = pathlib.Path(sys.argv[1]); checkpoint_sha = sys.argv[2]; canonical = pathlib.Path(sys.argv[3])
evaluation_path = run / 'evaluation.json'; report_path = run / 'arc-report.json'
predictions_path = run / 'arc-predictions.jsonl'
metadata_path = run / 'arc-predictions.jsonl.metadata.json'
for path in (evaluation_path, report_path, predictions_path, metadata_path):
    if not path.is_file(): raise RuntimeError('missing completed artifact: ' + path.name)
evaluation = json.loads(evaluation_path.read_text())
if evaluation.get('examples') != 64 or evaluation.get('metadata', {}).get('seed') != 44:
    raise RuntimeError('held-out evaluation identity/count mismatch')
sanity = evaluation.get('sanity', {})
for key in ('all_native_cache_controls_passed', 'all_suffix_calls_consumed_cache'):
    if sanity.get(key) is not True: raise RuntimeError('held-out cache control failed: ' + key)
report = json.loads(report_path.read_text()); metadata = json.loads(metadata_path.read_text())
if report.get('schema') != 'kvlingo-arc-challenge-report.v1': raise RuntimeError('ARC report schema mismatch')
if report.get('scope') != 'full-arc-challenge-test' or report.get('case_count') != 1172:
    raise RuntimeError('ARC report is smoke or incomplete')
if report.get('checkpoint_training_seed') != 44: raise RuntimeError('ARC report seed mismatch')
generation = report.get('generation', {})
if generation.get('decoding') != 'greedy' or generation.get('max_new_tokens') != 1024 or generation.get('paper_matched') is not True:
    raise RuntimeError('ARC generation protocol mismatch')
identity = report.get('identity', {}); checkpoint = identity.get('checkpoint', {})
if checkpoint.get('sha256') != checkpoint_sha or checkpoint.get('training_seed') != 44:
    raise RuntimeError('ARC report checkpoint identity mismatch')
protocol = identity.get('protocol', {})
if protocol.get('limit') is not None or protocol.get('prompt_budget') != 3072 or protocol.get('max_new_tokens') != 1024 or protocol.get('decoding') != 'greedy':
    raise RuntimeError('ARC run identity protocol mismatch')
if metadata.get('identity') != identity: raise RuntimeError('ARC resume metadata identity differs from report')
digest = hashlib.sha256(); size = 0; rows = []; ids = set()
with predictions_path.open('rb') as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b''):
        size += len(chunk); digest.update(chunk)
with predictions_path.open() as handle:
    for line in handle:
        if not line.strip(): continue
        row = json.loads(line); rows.append(row); ids.add(row.get('id'))
prediction_meta = report.get('predictions', {})
if prediction_meta.get('path') != str(canonical / 'arc-predictions.jsonl'):
    raise RuntimeError('ARC report canonical prediction path mismatch')
if prediction_meta.get('bytes') != size or prediction_meta.get('sha256') != digest.hexdigest():
    raise RuntimeError('ARC predictions differ from report')
if len(rows) != 1172 or len(ids) != 1172 or None in ids:
    raise RuntimeError('ARC predictions incomplete or duplicate')
print(json.dumps({'evaluation_examples': 64, 'cache_controls_passed': True,
                  'arc_case_count': 1172, 'arc_checkpoint_sha256': checkpoint_sha,
                  'arc_predictions_sha256': digest.hexdigest(),
                  'arc_report_sha256': hashlib.sha256(report_path.read_bytes()).hexdigest(),
                  'arc_metadata_sha256': hashlib.sha256(metadata_path.read_bytes()).hexdigest()}, sort_keys=True))
"""

REMOTE_DESTINATION_PREFLIGHT = r"""
import json, pathlib, sys
root, original_state, handoff_path, canonical, import_path, staging = map(pathlib.Path, sys.argv[1:])
state = json.loads(original_state.read_text())
phases = state.get('phases', [])
if any(str(phase.get('name', '')).startswith('seed44') for phase in phases):
    raise RuntimeError('original host213 pipeline dispatched seed44')
handoff = json.loads(handoff_path.read_text())
if handoff.get('schema') != 'kvlingo-phase-handoff.v1': raise RuntimeError('invalid handoff schema')
required = {'seed42_training_completed': True, 'seed42_training_updates': 5000,
            'original_future_seed44_disabled': True, 'original_gpu_lease_released': True}
for key, expected in required.items():
    if handoff.get(key) != expected: raise RuntimeError('invalid handoff field: ' + key)
if not isinstance(handoff.get('original_exit'), dict) or handoff['original_exit'].get('exit_code') in (None, 0):
    raise RuntimeError('handoff lacks truthful interrupted original exit')
checkpoint_sha = handoff.get('checkpoint_sha256', '')
if len(checkpoint_sha) != 64 or any(c not in '0123456789abcdef' for c in checkpoint_sha):
    raise RuntimeError('handoff checkpoint identity is invalid')
if canonical.exists(): raise RuntimeError('canonical seed44 run already exists')
if import_path.exists(): raise RuntimeError('seed44 import evidence already exists')
if staging.exists(): raise RuntimeError('seed44 remote staging already exists')
print(json.dumps({'original_phase_names': [p.get('name') for p in phases],
                  'handoff_sha256': __import__('hashlib').sha256(handoff_path.read_bytes()).hexdigest(),
                  'canonical_absent': True, 'import_absent': True, 'staging_absent': True}, sort_keys=True))
"""

REMOTE_MKDIR_PARENT = r"""
import pathlib, sys
path = pathlib.Path(sys.argv[1])
path.parent.mkdir(parents=True, exist_ok=True)
if path.exists(): raise RuntimeError('conflicting remote path: ' + str(path))
path.mkdir()
print('{}')
"""

REMOTE_VERIFY_PAYLOAD = r"""
import hashlib, json, pathlib, stat, sys
staging = pathlib.Path(sys.argv[1]); expected_manifest_sha = sys.argv[2]
manifest_path = staging / 'collection-manifest.json'
if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != expected_manifest_sha:
    raise RuntimeError('collection manifest hash mismatch')
manifest = json.loads(manifest_path.read_text())
def tree(root):
    result = {}
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root).as_posix(); mode = path.lstat().st_mode
        if stat.S_ISDIR(mode): continue
        if not stat.S_ISREG(mode): raise RuntimeError('non-regular payload member: ' + rel)
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(8 << 20), b''): digest.update(chunk)
        result[rel] = {'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}
    return result
if tree(staging / 'run') != manifest['run_files']: raise RuntimeError('remote run hash mismatch')
if tree(staging / 'evidence') != manifest['evidence_files']: raise RuntimeError('remote evidence hash mismatch')
print(json.dumps({'run_files': len(manifest['run_files']),
                  'evidence_files': len(manifest['evidence_files']),
                  'file_hashes_verified': True}, sort_keys=True))
"""

REMOTE_FINALIZE = r"""
import hashlib, json, os, pathlib, stat, sys, time
staging, canonical, import_path, original_state, handoff_path = map(pathlib.Path, sys.argv[1:6])
manifest_sha = sys.argv[6]
if canonical.exists() or import_path.exists(): raise RuntimeError('final destination collision')
state = json.loads(original_state.read_text())
if any(str(p.get('name', '')).startswith('seed44') for p in state.get('phases', [])):
    raise RuntimeError('original pipeline dispatched seed44 before finalize')
handoff = json.loads(handoff_path.read_text())
if handoff.get('schema') != 'kvlingo-phase-handoff.v1': raise RuntimeError('handoff schema changed')
for key, expected in {'seed42_training_completed': True, 'seed42_training_updates': 5000,
                      'original_future_seed44_disabled': True,
                      'original_gpu_lease_released': True}.items():
    if handoff.get(key) != expected: raise RuntimeError('handoff changed: ' + key)
if not isinstance(handoff.get('original_exit'), dict) or handoff['original_exit'].get('exit_code') in (None, 0):
    raise RuntimeError('handoff interrupted-exit evidence changed')
checkpoint_sha = handoff.get('checkpoint_sha256', '')
if len(checkpoint_sha) != 64 or any(c not in '0123456789abcdef' for c in checkpoint_sha):
    raise RuntimeError('handoff checkpoint identity changed')
manifest_path = staging / 'collection-manifest.json'
if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != manifest_sha:
    raise RuntimeError('collection manifest changed before finalize')
manifest = json.loads(manifest_path.read_text())
def tree(root):
    result = {}
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root).as_posix(); mode = path.lstat().st_mode
        if stat.S_ISDIR(mode): continue
        if not stat.S_ISREG(mode): raise RuntimeError('non-regular final member: ' + rel)
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(8 << 20), b''): digest.update(chunk)
        result[rel] = {'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}
    return result
if tree(staging / 'run') != manifest['run_files']: raise RuntimeError('run changed before finalize')
if tree(staging / 'evidence') != manifest['evidence_files']: raise RuntimeError('evidence changed before finalize')
canonical.parent.mkdir(parents=True, exist_ok=True); import_path.parent.mkdir(parents=True, exist_ok=True)
if staging.stat().st_dev != canonical.parent.stat().st_dev or staging.stat().st_dev != import_path.parent.stat().st_dev:
    raise RuntimeError('staging and final paths are not on one filesystem')
os.rename(staging / 'run', canonical)
os.rename(staging, import_path)
receipt = {'schema': 'kvlingo-seed44-host-import.v1', 'complete': True, 'failed': False,
           'source_host': '68.209.73.165', 'destination_host': '68.209.74.213',
           'source_job_exit_code': 0, 'source_pipeline_complete': True,
           'file_hashes_verified': True, 'training_updates': 5000, 'training_seed': 44,
           'canonical_run': str(canonical), 'collection_manifest_sha256': manifest_sha,
           'source_job_receipt_sha256': manifest['source_job_receipt_sha256'],
           'source_pipeline_receipt_sha256': manifest['source_pipeline_receipt_sha256'],
           'source_checkpoint_verification': manifest['source_checkpoint_verification'],
           'destination_checkpoint_verification': manifest['destination_checkpoint_verification'],
           'source_run_artifact_verification': manifest['source_run_artifact_verification'],
           'destination_run_artifact_verification': manifest['destination_run_artifact_verification'],
           'remote_pids_are_evidence_only': True, 'finished': time.time()}
temporary = import_path / '.receipt.json.tmp'
with temporary.open('x') as handle:
    json.dump(receipt, handle, indent=2, sort_keys=True); handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
os.rename(temporary, import_path / 'receipt.json')
for directory in (canonical.parent, import_path.parent, import_path):
    descriptor = os.open(directory, os.O_RDONLY); os.fsync(descriptor); os.close(descriptor)
print(json.dumps(receipt, sort_keys=True))
"""


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_manifest(root: Path) -> dict[str, dict[str, Any]]:
    if not root.is_dir():
        raise RuntimeError(f"tree is not a directory: {root}")
    result: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise RuntimeError(f"non-regular tree member: {relative}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise RuntimeError(f"non-regular tree member: {relative}")
        result[relative] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return result


def source_terminal_state(state: dict[str, Any]) -> str:
    job = state.get("job_exit")
    pipeline = state.get("pipeline")
    launch_error = state.get("launch_error")
    if launch_error is not None:
        raise RuntimeError(f"source wrapper admission/launch failed: {launch_error}")
    if isinstance(job, dict) and job.get("exit_code") != 0:
        raise RuntimeError(f"source wrapper failed: {job}")
    if isinstance(pipeline, dict):
        for phase in pipeline.get("phases", []):
            if "exit_code" in phase and phase["exit_code"] != 0:
                raise RuntimeError(f"source pipeline phase failed: {phase}")
    if isinstance(job, dict) and job.get("exit_code") == 0:
        if not isinstance(pipeline, dict) or pipeline.get("complete") is not True:
            raise RuntimeError("source wrapper succeeded without a complete pipeline")
        if pipeline.get("spec_sha256") != SOURCE_SPEC_SHA256:
            raise RuntimeError("source pipeline spec identity mismatch")
        expected = ["seed44-training", "seed44-arc"]
        phases = pipeline.get("phases", [])
        if [phase.get("name") for phase in phases] != expected:
            raise RuntimeError("source pipeline phase identity mismatch")
        if any(phase.get("exit_code") != 0 or phase.get("missing_outputs") for phase in phases):
            raise RuntimeError("source pipeline completion evidence is invalid")
        return "ready"
    return "waiting"


def verify_source_receipts(evidence: Path, source_state: dict[str, Any]) -> None:
    job_exit = json.loads((evidence / "source-job-exit.json").read_text())
    pipeline = json.loads((evidence / "source-pipeline.json").read_text())
    launched = json.loads((evidence / "source-job-launched.json").read_text())
    if job_exit != source_state["job_exit"]:
        raise RuntimeError("source job receipt changed during transfer")
    if pipeline != source_state["pipeline"]:
        raise RuntimeError("source pipeline receipt changed during transfer")
    if launched.get("command") != EXPECTED_PIPELINE_COMMAND:
        raise RuntimeError("source launched command differs from frozen seed44 pipeline")


class Collector:
    def __init__(self) -> None:
        self.started = time.monotonic()
        self.deadline = self.started + DEADLINE_SECONDS
        self.commands: list[dict[str, Any]] = []
        self.state_path = LOCAL_STAGING / "collector-state.json"
        self.local_claimed = False

    def remaining(self) -> float:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("24-hour collection deadline expired")
        return remaining

    def run(self, command: list[str], *, capture: bool = True) -> str:
        self.remaining()
        entry = {"argv": command, "started": time.time()}
        self.commands.append(entry)
        completed = subprocess.run(
            command,
            check=False,
            text=True,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.PIPE if capture else None,
            timeout=self.remaining(),
        )
        entry.update({"finished": time.time(), "returncode": completed.returncode})
        if completed.returncode:
            if capture:
                entry["stdout"] = completed.stdout[-4000:]
                entry["stderr"] = completed.stderr[-4000:]
            self.save_state("command-failed")
            raise RuntimeError(f"command failed ({completed.returncode}): {command}")
        return completed.stdout if capture else ""

    def remote_json(self, host: str, interpreter: str, code: str, *args: str) -> Any:
        remote_command = shlex.join([interpreter, "-c", code, *args])
        output = self.run([*SSH_BASE, host, remote_command])
        return json.loads(output)

    def save_state(self, phase: str, **extra: Any) -> None:
        atomic_json(
            self.state_path,
            {"schema": "kvlingo-seed44-collector-state.v1", "phase": phase,
             "updated": time.time(), "commands": self.commands, **extra},
        )

    def wait_source(self) -> dict[str, Any]:
        while True:
            state = self.remote_json(
                SOURCE, "python3", REMOTE_READ_STATE, f"{SOURCE_JOB}/exit.json",
                SOURCE_PIPELINE, f"{SOURCE_JOB}/launch-error.json",
            )
            status = source_terminal_state(state)
            self.save_state("waiting-source" if status == "waiting" else "source-complete",
                            source_state=state)
            if status == "ready":
                return state
            time.sleep(min(POLL_SECONDS, self.remaining()))

    def destination_preflight(self) -> dict[str, Any]:
        return self.remote_json(
            DESTINATION, "python3", REMOTE_DESTINATION_PREFLIGHT, ROOT,
            DESTINATION_ORIGINAL_PIPELINE, DESTINATION_HANDOFF, DESTINATION_RUN,
            DESTINATION_IMPORT, DESTINATION_STAGING,
        )

    def scp_from(self, remote_path: str, local_path: Path, *, recursive: bool = False) -> None:
        recursion = ["-r"] if recursive else []
        self.run([*SCP_BASE, *recursion, f"{SOURCE}:{remote_path}", str(local_path)],
                 capture=False)

    def collect(self) -> dict[str, Any]:
        LOCAL_STAGING.mkdir(mode=0o700, parents=False, exist_ok=False)
        self.local_claimed = True
        payload = LOCAL_STAGING / "payload"
        evidence = payload / "evidence"
        evidence.mkdir(parents=True)
        source_state = self.wait_source()
        destination_preflight = self.destination_preflight()

        source_checkpoint = self.remote_json(
            SOURCE, f"{ROOT}/runtime-kvlingo/bin/python", REMOTE_CHECKPOINT,
            f"{SOURCE_RUN}/stage2-last.pt", DATA_SHA256,
        )
        source_artifacts = self.remote_json(
            SOURCE, "python3", REMOTE_VERIFY_RUN_ARTIFACTS, SOURCE_RUN,
            source_checkpoint["sha256"], SOURCE_RUN,
        )
        source_manifest = self.remote_json(
            SOURCE, "python3", REMOTE_TREE_MANIFEST, SOURCE_RUN
        )
        self.scp_from(SOURCE_RUN, payload / "run", recursive=True)
        receipt_paths = {
            "source-job-exit.json": f"{SOURCE_JOB}/exit.json",
            "source-job-launched.json": f"{SOURCE_JOB}/launched.json",
            "source-pipeline.json": SOURCE_PIPELINE,
            "source-spec.json": SOURCE_SPEC,
        }
        for name, remote_path in receipt_paths.items():
            self.scp_from(remote_path, evidence / name)

        if tree_manifest(payload / "run") != source_manifest:
            raise RuntimeError("local run differs from source file manifest")
        if self.remote_json(SOURCE, "python3", REMOTE_TREE_MANIFEST, SOURCE_RUN) != source_manifest:
            raise RuntimeError("source run changed during transfer")
        if sha256_file(evidence / "source-spec.json") != SOURCE_SPEC_SHA256:
            raise RuntimeError("source seed44 spec identity mismatch")
        verify_source_receipts(evidence, source_state)

        manifest = {
            "schema": "kvlingo-seed44-collection-manifest.v1",
            "source_host": SOURCE_HOST,
            "destination_host": DESTINATION_HOST,
            "source_run": SOURCE_RUN,
            "destination_run": DESTINATION_RUN,
            "source_job_receipt_sha256": sha256_file(evidence / "source-job-exit.json"),
            "source_pipeline_receipt_sha256": sha256_file(evidence / "source-pipeline.json"),
            "source_checkpoint_verification": source_checkpoint,
            "source_run_artifact_verification": source_artifacts,
            "destination_preflight": destination_preflight,
            "run_files": source_manifest,
            "evidence_files": tree_manifest(evidence),
            "created": time.time(),
        }
        manifest_path = payload / "collection-manifest.json"
        atomic_json(manifest_path, manifest)
        manifest_sha = sha256_file(manifest_path)
        self.save_state("local-verified", manifest_sha256=manifest_sha)

        self.remote_json(DESTINATION, "python3", REMOTE_MKDIR_PARENT, DESTINATION_STAGING)
        self.run([*SCP_BASE, "-r", str(payload / "run"),
                  f"{DESTINATION}:{DESTINATION_STAGING}/run"], capture=False)
        self.run([*SCP_BASE, "-r", str(evidence),
                  f"{DESTINATION}:{DESTINATION_STAGING}/evidence"], capture=False)
        self.run([*SCP_BASE, str(manifest_path),
                  f"{DESTINATION}:{DESTINATION_STAGING}/collection-manifest.json"], capture=False)
        remote_payload = self.remote_json(
            DESTINATION, "python3", REMOTE_VERIFY_PAYLOAD, DESTINATION_STAGING, manifest_sha
        )
        destination_checkpoint = self.remote_json(
            DESTINATION, f"{ROOT}/runtime/bin/python", REMOTE_CHECKPOINT,
            f"{DESTINATION_STAGING}/run/stage2-last.pt", DATA_SHA256,
        )
        if destination_checkpoint != source_checkpoint:
            raise RuntimeError("destination checkpoint verification differs from source")
        destination_artifacts = self.remote_json(
            DESTINATION, "python3", REMOTE_VERIFY_RUN_ARTIFACTS,
            f"{DESTINATION_STAGING}/run", destination_checkpoint["sha256"], DESTINATION_RUN,
        )
        if destination_artifacts != source_artifacts:
            raise RuntimeError("destination completed artifacts differ from source verification")

        manifest["destination_checkpoint_verification"] = destination_checkpoint
        manifest["destination_run_artifact_verification"] = destination_artifacts
        # Updating the manifest requires replacing the staged copy, then re-verifying it.
        atomic_json(manifest_path, manifest)
        manifest_sha = sha256_file(manifest_path)
        self.run([*SCP_BASE, str(manifest_path),
                  f"{DESTINATION}:{DESTINATION_STAGING}/collection-manifest.json"], capture=False)
        remote_payload = self.remote_json(
            DESTINATION, "python3", REMOTE_VERIFY_PAYLOAD, DESTINATION_STAGING, manifest_sha
        )
        self.save_state("remote-verified", manifest_sha256=manifest_sha,
                        remote_payload=remote_payload)

        receipt = self.remote_json(
            DESTINATION, "python3", REMOTE_FINALIZE, DESTINATION_STAGING,
            DESTINATION_RUN, DESTINATION_IMPORT, DESTINATION_ORIGINAL_PIPELINE,
            DESTINATION_HANDOFF, manifest_sha,
        )
        self.save_state("complete", receipt=receipt)
        return receipt


def main() -> int:
    collector = Collector()
    try:
        receipt = collector.collect()
    except BaseException as error:
        failure = {
            "schema": "kvlingo-seed44-collector-failure.v1",
            "failed": True,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "time": time.time(),
            "commands": collector.commands,
        }
        if collector.local_claimed:
            atomic_json(LOCAL_STAGING / "failure.json", failure)
        print(json.dumps(failure, indent=2, sort_keys=True), file=sys.stderr)
        return 1
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
