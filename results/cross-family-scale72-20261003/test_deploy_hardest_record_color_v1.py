from __future__ import annotations

import base64
from contextlib import redirect_stdout
import fcntl
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / 'deploy_hardest_record_color_v1.py'


def module():
    spec = importlib.util.spec_from_file_location('hardest_record_color_deployer_tested', SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True) + '\n')


def fixture(value, tmp_path, monkeypatch):
    root = tmp_path / 'host'
    local = tmp_path / 'local'
    root.mkdir()
    local.mkdir()
    monkeypatch.setattr(value, 'ROOT', str(root))
    monkeypatch.setattr(value, 'HERE', local)
    for name in value.EXPECTED_FILES:
        (local / name).write_text('{}\n' if name.endswith('.json') else '# fixture\n')
    source = local / 'supervise_hardest_record_color_v1.py'
    source.write_text(
        'import fcntl,hashlib,json,os\nfrom pathlib import Path\n'
        f'ROOT=Path({str(root)!r})\nSOURCE=ROOT/"hardest-record-color-src-v1"\nOUTPUT=ROOT/"hardest-record-color-v1"\n'
        f'MANIFEST_FILES={set(value.EXPECTED_FILES)!r}\n'
        'def record(name):\n'
        ' with (ROOT/"h100-campaign.lock").open("a+") as other:\n'
        '  try: fcntl.flock(other.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)\n'
        '  except BlockingIOError: pass\n'
        '  else: raise AssertionError("guard ran without campaign lock")\n'
        ' with (ROOT/"guard-events.jsonl").open("a") as f:f.write(json.dumps(name)+chr(10))\n'
        'def verify_source():\n'
        ' record("source")\n'
        ' data=json.loads((ROOT/"admission.json").read_text())\n'
        ' if data.get("source_invalid"):raise RuntimeError("source lineage differs")\n'
        ' if data.get("initialize_cuda"):\n'
        '  import torch\n'
        '  torch.cuda.initialized=True\n'
        ' return (hashlib.sha256((SOURCE/"deployment-manifest.json").read_bytes()).hexdigest(),"production",{"prior":"bound"})\n'
        'def require_fresh_stage(stage):\n'
        ' record("fresh-"+stage)\n'
        ' if any(p.exists() for p in (OUTPUT/stage,ROOT/("hardest-record-color-v1-"+stage+".log"),ROOT/("hardest-record-color-v1-"+stage+"-exit.json"))):raise FileExistsError("stage already started")\n'
        'def verify_preparation_receipt(source_hash):\n'
        ' record("prepare-proof")\n'
        ' data=json.loads((ROOT/"admission.json").read_text())\n'
        ' if data.get("prepare")!="complete":raise RuntimeError("preparation receipt differs")\n'
        'def verify_independent_preparation(source_hash):\n'
        ' verify_preparation_receipt(source_hash);record("audit-proof")\n'
        ' data=json.loads((ROOT/"admission.json").read_text())\n'
        ' if data.get("audit")!="complete":raise RuntimeError("independent preparation incomplete")\n'
        ' return {"cpu_only":True,"validation_passed":True}\n'
        'def gpu_admission():\n'
        ' record("gpu")\n'
        ' data=json.loads((ROOT/"admission.json").read_text())\n'
        ' if not data["idle"]:raise RuntimeError("selected GPUs occupied")\n'
        ' if data["memory_free"]<74000:raise RuntimeError("selected GPUs lack capacity")\n'
        ' return {"gpu_indices":[0,1,2,3],"memory_free":data["memory_free"],"preserved_other_gpu_pid":99}\n'
    )
    (local / 'train_hardest_record_color_v1.py').write_text('def _validate_policy_fields(policy):\n assert policy["candidate"]=="hardest-record-color-v1"\n')
    policy = {'schema_version': 'scale72-hardest-record-color-policy/v1', 'candidate': value.CANDIDATE, 'source_version': value.SOURCE,
              'attention_audit_sha256': value.ATTENTION_AUDIT_SHA256}
    for field, name in {'candidate_script_sha256': 'train_hardest_record_color_v1.py', 'objective_script_sha256': 'hardest_record_color_objective_v1.py',
                        'neighbor_margin_objective_script_sha256': 'neighbor_margin_objective_v1.py',
                        'plan_sha256': 'dev-next-iteration-analysis-v13.md', 'rationale_sha256': 'dev-next-iteration-analysis-v13.md',
                        'lower_lr_audit_sha256': 'independent-development-validation-lower-lr-v2.json'}.items():
        policy[field] = sha(local / name)
    write(local / 'policy.json', policy)
    monkeypatch.setattr(value, 'FILES', {name: local / name for name in value.EXPECTED_FILES})
    audit = root / value.ATTENTION_AUDIT
    audit.parent.mkdir(parents=True)
    audit.write_bytes((HERE / 'remote-evidence' / value.ATTENTION_AUDIT).read_bytes())
    for relative in value.CURRENT_EVIDENCE:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((HERE / 'remote-evidence' / relative).read_bytes())
    write(root / 'admission.json', {'prepare': 'complete', 'audit': 'complete', 'idle': True, 'memory_free': 75000})
    (root / 'unrelated-job.txt').write_text('GPU4-7 untouched')
    return root


def execute_remote(value, phase, monkeypatch, *, bundle=None, cuda_initialized=False):
    script = value.render_remote(value.build_bundle(phase) if bundle is None else bundle)
    state = SimpleNamespace(initialized=cuda_initialized)
    state.is_initialized = lambda: state.initialized
    env = dict(os.environ)
    old_bytecode = sys.dont_write_bytecode
    namespace: dict[str, Any] = {'__name__': '__main__'}
    output = io.StringIO()
    try:
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=state))
            with redirect_stdout(output):
                exec(compile(script, 'generated_remote_test', 'exec'), namespace)
        return json.loads(output.getvalue())
    finally:
        if 'lock' in namespace:
            namespace['lock'].close()
        os.environ.clear()
        os.environ.update(env)
        sys.dont_write_bytecode = old_bytecode


def capture_launch(value, root, monkeypatch, *, error=False):
    calls = []
    def popen(command, **kwargs):
        with (root / 'h100-campaign.lock').open('a+') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == ''
        assert kwargs['env']['HF_HUB_OFFLINE'] == '1'
        assert kwargs['env']['PYTHONDONTWRITEBYTECODE'] == '1'
        assert kwargs['cwd'] == root / value.SOURCE
        assert kwargs['start_new_session'] is True
        calls.append(command)
        if error:
            raise OSError('fixture spawn failure')
        return SimpleNamespace(pid=12345)
    monkeypatch.setattr(value.subprocess, 'Popen', popen)
    return calls


def events(root):
    path = root / 'guard-events.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_real_bundle_has_exact_bound_eight_files_and_no_private_payload():
    value = module()
    bundle = value.build_bundle('deploy')
    assert len(bundle['files']) == 8
    assert set(bundle['files']) == value.EXPECTED_FILES
    assert bundle['manifest_sha256'] == hashlib.sha256(value.serialized(bundle['manifest'])).hexdigest()
    assert bundle['policy_sha256'] == bundle['manifest']['files']['policy.json']
    assert value.HOST == 'ubuntu@209.20.157.40'
    assert not any(name.endswith(('.pt', '.jsonl', '.safetensors')) for name in bundle['files'])
    assert 'audit' not in bundle


@pytest.mark.parametrize('relative', list(module().CURRENT_EVIDENCE))
def test_current_rejection_and_diagnostic_pins_are_required(tmp_path, monkeypatch, relative):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    (root / relative).write_text('{}\n')
    with pytest.raises(ValueError, match='record-order or diagnostic evidence differs'):
        execute_remote(value, 'deploy', monkeypatch)
    assert not (root / value.SOURCE).exists()


def test_rejected_predecessor_final_is_refused(tmp_path, monkeypatch):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    (root / 'record-order-evaluation-v2/final').mkdir()
    with pytest.raises(ValueError, match='final must remain unused'):
        execute_remote(value, 'deploy', monkeypatch)
    assert not (root / value.SOURCE).exists()


@pytest.mark.parametrize('phase', ['final', 'development', 'train', 'smoke', 'evaluate'])
def test_only_four_prospective_phases_allowed(phase):
    value = module()
    with pytest.raises(ValueError, match='phase or source inventory'):
        value.build_bundle(phase)
    with pytest.raises(SystemExit):
        value.main([phase])


@pytest.mark.parametrize('name', ['train_hardest_record_color_v1.py', 'hardest_record_color_objective_v1.py', 'neighbor_margin_objective_v1.py',
                                 'dev-next-iteration-analysis-v13.md', 'independent-development-validation-lower-lr-v2.json'])
def test_local_policy_bound_file_mutation_refused(tmp_path, monkeypatch, name):
    value = module()
    fixture(value, tmp_path, monkeypatch)
    with value.FILES[name].open('a') as stream:
        stream.write('\n# mutation\n')
    with pytest.raises(ValueError, match='source binding'):
        value.build_bundle('deploy')


def test_deployment_writes_new_source_only_and_preserves_every_attempt(tmp_path, monkeypatch):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    audit_before = (root / value.ATTENTION_AUDIT).read_bytes()
    receipt = execute_remote(value, 'deploy', monkeypatch)
    assert receipt['status'] == 'deployed'
    source = root / value.SOURCE
    assert {path.name for path in source.iterdir()} == value.EXPECTED_FILES | {'deployment-manifest.json'}
    assert all(path.stat().st_mode & 0o222 == 0 for path in source.iterdir())
    assert receipt['private_tensors_transferred'] is False and receipt['frozen_datasets_transferred'] is False
    assert sha(source / 'deployment-manifest.json') == receipt['source_manifest_sha256']
    assert (root / value.ATTENTION_AUDIT).read_bytes() == audit_before
    assert not (root / value.CANDIDATE).exists()
    assert events(root) == []
    with pytest.raises(FileExistsError):
        execute_remote(value, 'deploy', monkeypatch)


@pytest.mark.parametrize('mutation', ['bytes', 'manifest_digest', 'policy_digest', 'private_file', 'phase', 'syntax'])
def test_remote_bundle_mutations_refused_before_source_creation(tmp_path, monkeypatch, mutation):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    bundle = value.build_bundle('deploy')
    if mutation in ('bytes', 'syntax'):
        raw = b'broken syntax (' if mutation == 'syntax' else b'# changed\n'
        bundle['files']['hardest_record_color_objective_v1.py'] = base64.b64encode(raw).decode()
        if mutation == 'syntax':
            bundle['manifest']['files']['hardest_record_color_objective_v1.py'] = hashlib.sha256(raw).hexdigest()
            bundle['manifest_sha256'] = hashlib.sha256(value.serialized(bundle['manifest'])).hexdigest()
    elif mutation == 'manifest_digest':
        bundle['manifest_sha256'] = '0' * 64
    elif mutation == 'policy_digest':
        bundle['policy_sha256'] = '0' * 64
    elif mutation == 'private_file':
        bundle['files']['private.pt'] = base64.b64encode(b'private').decode()
    else:
        bundle['phase'] = 'final'
    with pytest.raises((ValueError, SyntaxError)):
        execute_remote(value, 'deploy', monkeypatch, bundle=bundle)
    assert not (root / value.SOURCE).exists()


def test_staged_canonical_attention_audit_is_required_not_uploaded(tmp_path, monkeypatch):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    write(root / value.ATTENTION_AUDIT, {'fake': True})
    with pytest.raises(ValueError, match='attention audit differs'):
        execute_remote(value, 'deploy', monkeypatch)
    assert not (root / value.SOURCE).exists()


@pytest.mark.parametrize('phase,expected', [
    ('prepare', ['source', 'fresh-prepare', 'source']),
    ('audit', ['source', 'prepare-proof', 'source']),
    ('gpu', ['source', 'prepare-proof', 'audit-proof', 'fresh-smoke', 'fresh-train', 'gpu', 'source']),
])
def test_each_launch_reuses_guards_under_lock_and_releases_for_supervisor(tmp_path, monkeypatch, phase, expected):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    execute_remote(value, 'deploy', monkeypatch)
    calls = capture_launch(value, root, monkeypatch)
    receipt = execute_remote(value, phase, monkeypatch)
    assert receipt['status'] == 'launched' and receipt['worker_pid'] == 12345
    assert receipt['cuda_initialized'] is False
    assert events(root) == expected
    assert calls == [[str(root / 'runtime-v2/bin/python'), '-u', str(root / value.SOURCE / 'supervise_hardest_record_color_v1.py'), '--phase', phase]]
    assert (root / 'unrelated-job.txt').read_text() == 'GPU4-7 untouched'
    with pytest.raises(FileExistsError):
        execute_remote(value, phase, monkeypatch)
    assert len(calls) == 1


@pytest.mark.parametrize('phase,key,replacement', [
    ('audit', 'prepare', 'running'), ('gpu', 'prepare', 'failed'), ('gpu', 'audit', 'running'),
    ('gpu', 'idle', False), ('gpu', 'memory_free', 73999), ('prepare', 'source_invalid', True),
    ('prepare', 'initialize_cuda', True),
])
def test_failed_admission_is_reserved_and_preserved_without_launch(tmp_path, monkeypatch, phase, key, replacement):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    execute_remote(value, 'deploy', monkeypatch)
    calls = capture_launch(value, root, monkeypatch)
    state = json.loads((root / 'admission.json').read_text())
    state[key] = replacement
    write(root / 'admission.json', state)
    with pytest.raises(RuntimeError):
        execute_remote(value, phase, monkeypatch)
    name = {'prepare': 'prepare-hardest-record-color-v1', 'audit': 'audit-hardest-record-color-v1', 'gpu': 'hardest-record-color-v1'}[phase]
    failure = root / (name + '-launch-FAILED.json')
    previous = failure.read_bytes()
    assert json.loads(previous)['worker_pid'] is None
    assert not calls
    with pytest.raises(FileExistsError):
        execute_remote(value, phase, monkeypatch)
    assert failure.read_bytes() == previous


def test_cuda_already_initialized_refuses_before_source_guard(tmp_path, monkeypatch):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    execute_remote(value, 'deploy', monkeypatch)
    with pytest.raises(RuntimeError, match='began with CUDA'):
        execute_remote(value, 'prepare', monkeypatch, cuda_initialized=True)
    assert events(root) == []


@pytest.mark.parametrize('artifact', ['hardest-record-color-v1-smoke-exit.json', 'hardest-record-color-v1-train.log',
                                    'hardest-record-color-v1/smoke', 'hardest-record-color-v1/development', 'hardest-record-color-v1/final',
                                    'hardest-record-color-v1-launch-reserved.json', 'hardest-record-color-v1-FAILED.json'])
def test_gpu_existing_attempts_are_never_restarted(tmp_path, monkeypatch, artifact):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    execute_remote(value, 'deploy', monkeypatch)
    path = root / artifact
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('existing')
    calls = capture_launch(value, root, monkeypatch)
    with pytest.raises(FileExistsError):
        execute_remote(value, 'gpu', monkeypatch)
    assert path.read_text() == 'existing' and not calls


def test_changed_deployed_source_refused_before_reservation(tmp_path, monkeypatch):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    execute_remote(value, 'deploy', monkeypatch)
    path = root / value.SOURCE / 'hardest_record_color_objective_v1.py'
    path.chmod(0o644)
    path.write_text('# changed\n')
    with pytest.raises(ValueError, match='deployed source differs'):
        execute_remote(value, 'prepare', monkeypatch)
    assert not (root / 'prepare-hardest-record-color-v1-launch-reserved.json').exists()


def test_spawn_failure_preserves_log_and_failed_receipt(tmp_path, monkeypatch):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    execute_remote(value, 'deploy', monkeypatch)
    capture_launch(value, root, monkeypatch, error=True)
    with pytest.raises(OSError, match='fixture spawn failure'):
        execute_remote(value, 'prepare', monkeypatch)
    assert (root / 'prepare-hardest-record-color-v1-supervisor.log').exists()
    assert (root / 'prepare-hardest-record-color-v1-launch-FAILED.json').exists()
    assert not (root / 'prepare-hardest-record-color-v1-launch.json').exists()


def test_held_campaign_lock_prevents_all_remote_mutations(tmp_path, monkeypatch):
    value = module()
    root = fixture(value, tmp_path, monkeypatch)
    with (root / 'h100-campaign.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            execute_remote(value, 'deploy', monkeypatch)
    assert not (root / value.SOURCE).exists()
    assert not (root / 'hardest-record-color-v1-deploy-reserved.json').exists()


def test_local_ssh_failure_is_reserved_once_and_does_not_claim_launch_failure(tmp_path, monkeypatch):
    value = module()
    fixture(value, tmp_path, monkeypatch)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        assert command[-1] == '-' and value.HOST in command
        return SimpleNamespace(returncode=255, stdout='', stderr='fixture connection lost')
    monkeypatch.setattr(value.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match='connection lost'):
        value.main(['prepare'])
    failed = value.HERE / 'remote-evidence/hardest-record-color-v1-prepare-client-FAILED.json'
    assert json.loads(failed.read_text())['remote_state_must_be_inspected'] is True
    with pytest.raises(FileExistsError):
        value.main(['prepare'])
    assert len(calls) == 1
