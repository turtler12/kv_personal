import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('oracle_gpu_operator_tests', HERE / 'operate_oracle_gpu_lily.py')
op = importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)
DESIGN = json.loads((HERE / 'gpu-design-v001.json').read_text())


@pytest.fixture
def packaged(tmp_path, monkeypatch):
    monkeypatch.setitem(op.FILES, 'gpu_runner.py', op.sha(HERE / 'gpu_runner.py'))
    root = tmp_path / 'campaign'
    (root / 'runs').mkdir(parents=True)
    monkeypatch.setattr(op, 'ROOT', str(root))
    receipt = op.package(HERE.parent, tmp_path / 'gpu.tar')
    bundle = root / op.VERSION
    op.install(receipt['archive'], receipt['archive_sha256'], receipt['deployment_sha256'], bundle)
    return root, bundle, receipt


@pytest.fixture
def cpu_prepared(packaged):
    root, _, _ = packaged
    design = copy.deepcopy(DESIGN)
    attempt = root / 'runs' / design['cpu_attempt']
    prep = attempt / 'result/preparation'
    prep.mkdir(parents=True)
    artifact = prep / 'case.json'
    op.write_json(artifact, {'immutable': True})
    item = dict(path='case.json', sha256=op.sha(artifact))
    row = dict(original_manifest_sha256=design['original_manifest_sha256'], original_case_ids=design['case_ids'],
        cases=[dict(id=i, cases=item, fixtures=item, token_receipt=item) for i in design['case_ids']])
    path = prep / 'preparation.json'
    op.write_json(path, row)
    design.update(cpu_preparation_path=str(path), cpu_preparation_sha256=op.sha(path))
    op.write_json(attempt / 'supervisor-status.json', dict(stage='completed', returncode=0))
    op.write_json(attempt / 'result/worker-receipt.json', dict(status='completed', stage='cpu-preflight',
        deployment_sha256=op.CPU_DEPLOYMENT_SHA, binding_sha256=op.BINDING_SHA,
        prior_deployment_sha256=op.PRIOR_DEPLOYMENT_SHA, preparation_sha256=design['cpu_preparation_sha256'],
        models_loaded=False, source_weights_loaded=False, cuda_initialized=False))
    return SimpleNamespace(validate_preparation=lambda row: row), design, attempt, artifact


def test_core_freeze_pending_blocks_package(tmp_path, monkeypatch):
    monkeypatch.setitem(op.FILES, 'gpu_runner.py', 'PENDING_REVIEW')
    with pytest.raises(ValueError, match='freeze pending'):
        op.package(HERE.parent, tmp_path / 'no.tar')
    assert not (tmp_path / 'no.tar').exists()


def test_package_dependency_bindings_real_bootstrap(packaged):
    _, bundle, receipt = packaged
    manifest = op.verify_deployment(bundle, receipt['deployment_sha256'])
    assert set(manifest['files']) == {'operate_oracle_gpu_lily.py','gpu_runner.py',op.DESIGN,op.PLAN}
    assert manifest['cpu_deployment_sha256'] == op.CPU_DEPLOYMENT_SHA
    assert manifest['cpu_entry_sha256'] == op.CPU_ENTRY_SHA
    assert manifest['scope'] == op.SCOPE and not (bundle / 'operator.py').exists()
    done = subprocess.run([sys.executable,'-S',str(bundle/'operate_oracle_gpu_lily.py'),'--help'],cwd=bundle,text=True,capture_output=True)
    assert done.returncode == 0, done.stderr
    assert 'admit' in done.stdout and '_worker' in done.stdout
    with pytest.raises(FileExistsError):
        op.install(receipt['archive'],receipt['archive_sha256'],receipt['deployment_sha256'],bundle)


def test_payload_scope_mutations_reject(packaged):
    _, bundle, receipt = packaged
    manifest=json.loads((bundle/'deployment.json').read_text())
    manifest['cpu_deployment_sha256']='wrong'
    with pytest.raises(ValueError,match='dependency/limits'):
        op.identity(manifest,bundle)
    (bundle/'gpu_runner.py').write_text('changed')
    with pytest.raises(ValueError,match='payload changed'):
        op.verify_deployment(bundle,receipt['deployment_sha256'])


def test_completed_cpu_preparation_bound_assets(cpu_prepared):
    cpu,design,_,artifact=cpu_prepared
    assert len(op.validate_cpu(cpu,design)['cases']) == 48
    artifact.write_text('changed')
    with pytest.raises(ValueError,match='bound file changed'):
        op.validate_cpu(cpu,design)


@pytest.mark.parametrize('name', ['supervisor','worker','panel_order','hash'])
def test_cpu_failure_and_identity_guards(cpu_prepared,name):
    cpu,design,attempt,_=cpu_prepared
    if name=='supervisor':
        op.write_json(attempt/'supervisor-status.json',dict(stage='failed',returncode=-9))
    elif name=='worker':
        op.write_json(attempt/'result/worker-receipt.json',dict(status='failed'))
    elif name=='panel_order':
        design['case_ids'].reverse()
    else:
        design['cpu_preparation_sha256']='0'*64
    with pytest.raises(ValueError):
        op.validate_cpu(cpu,design)


def fake_native(monkeypatch,helpers):
    g=SimpleNamespace(mem_available=lambda:64*1024**3,MIN_AVAILABLE=48*1024**3)
    n=SimpleNamespace(helpers=lambda _: (g,helpers,{}),verify_assets=lambda *a:None,TARGET='/frozen/target')
    cpu=SimpleNamespace(load_runtime=lambda *a:dict(source_tokenizer='source tokenizer only',target_tokenizer='target tokenizer',tokenizer_identity={'certified':True}),FILES={'nq-native-candidate-v001/harness.py':'pinned'})
    monkeypatch.setattr(op,'native',lambda:n)
    monkeypatch.setattr(op,'check_binding',lambda _:dict(production_dir='/production'))
    monkeypatch.setattr(op,'cpu_operator',lambda:cpu)
    monkeypatch.setattr(op,'validate_cpu',lambda *a:{})
    return n,g,cpu


def test_no_cpu_no_locks_or_launch(packaged,monkeypatch):
    root,bundle,receipt=packaged
    fake_native(monkeypatch,{'acquire_locks':lambda _:pytest.fail('must not acquire')})
    def fail(*a):
        raise ValueError('CPU incomplete')
    monkeypatch.setattr(op,'validate_cpu',fail)
    monkeypatch.setattr(op.subprocess,'Popen',lambda *a,**k:pytest.fail('must not launch'))
    attempt='nq-support-oracle-v001-lily-gpu-no-cpu'
    with pytest.raises(ValueError,match='CPU incomplete'):
        op.admit(bundle,receipt['deployment_sha256'],attempt)
    assert json.loads((root/'runs'/attempt/'launch-receipt.json').read_text())['stage']=='admission-failed'


def test_gpu_lock_ownership_single_intent(packaged,monkeypatch):
    _,bundle,receipt=packaged
    locks,closed,calls=[],[],[]
    fake_native(monkeypatch,{'acquire_locks':lambda paths:locks.extend(paths) or [20,21,22,23],
        'verify_empty_gpus':lambda:{'idle':True}})
    monkeypatch.setattr(op.os,'close',closed.append)
    monkeypatch.setattr(op.subprocess,'Popen',lambda *a,**k:calls.append((a,k)) or SimpleNamespace(pid=9))
    result=op.admit(bundle,receipt['deployment_sha256'],'nq-support-oracle-v001-lily-gpu-one')
    assert len(locks)==4 and locks[-2:]==[Path('/tmp/onetriangle-gpu-0.lock'),Path('/tmp/onetriangle-gpu-1.lock')]
    assert calls[0][1]['pass_fds']==(20,21,22,23) and closed==[20,21,22,23]
    assert result['limits']==(2700,64*1024**3)
    with pytest.raises(FileExistsError):
        op.admit(bundle,receipt['deployment_sha256'],'nq-support-oracle-v001-lily-gpu-two')
    assert len(calls)==1


def test_busy_gpu_refuses(packaged,monkeypatch):
    _,bundle,receipt=packaged
    def busy():
        raise RuntimeError('busy GPUs')
    fake_native(monkeypatch,{'acquire_locks':lambda _:[],'verify_empty_gpus':busy})
    monkeypatch.setattr(op.subprocess,'Popen',lambda *a,**k:pytest.fail('must not launch'))
    with pytest.raises(RuntimeError,match='busy'):
        op.admit(bundle,receipt['deployment_sha256'],'nq-support-oracle-v001-lily-gpu-busy')


def test_exact_supervisor_limits(monkeypatch):
    _,g,_=fake_native(monkeypatch,{})
    calls=[]
    g.supervise=lambda *a,**k:calls.append((a,k))
    op.supervise('/attempt',[1,2,3,4],['worker'])
    assert calls==[(('/attempt',[1,2,3,4],['worker'],'gpu'),dict(seconds=2700,rss_limit=64*1024**3))]


def test_cpu_rederivation_failure_prevents_any_model_load(packaged,monkeypatch):
    root,bundle,receipt=packaged
    directory=root/'runs/worker'
    directory.mkdir()
    fake_native(monkeypatch,{})
    def fail(*a):
        raise ValueError('CPU receipt differs')
    monkeypatch.setattr(op,'load_module',lambda *a:SimpleNamespace(prepare_panel=fail))
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(set_num_threads=lambda _:None,set_float32_matmul_precision=lambda _:None,
        cuda=SimpleNamespace(is_initialized=lambda:False,device_count=lambda:pytest.fail('GPU queried before CPU comparison'))))
    monkeypatch.setitem(sys.modules,'transformers',SimpleNamespace(AutoModelForImageTextToText=SimpleNamespace(from_pretrained=lambda *a,**k:pytest.fail('model loaded'))))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0,1')
    with pytest.raises(ValueError,match='CPU receipt differs'):
        op.run_worker(bundle,receipt['deployment_sha256'],directory)
    state=json.loads((directory/'worker-receipt.json').read_text())
    assert state['status']=='failed' and state['models_loaded'] is False


def test_success_loads_only_bf16_sdpa_cuda1_after_prepare(packaged,monkeypatch):
    root,bundle,receipt=packaged
    directory=root/'runs/worker'
    directory.mkdir()
    n,_,_=fake_native(monkeypatch,{})
    calls=[]
    def prepare(*a):
        calls.append('prepare')
        a[-1].mkdir()
        return {'prepared':True}
    def load(*a,**k):
        assert calls==['prepare']
        calls.append(('load',a,k))
        return object()
    def run(*a):
        assert a[1]['tokenizer_identity']=={'certified':True}
        calls.append('panel')
        (a[-1] / 'panel').mkdir()
        result = dict(status='complete', cases=48)
        op.write_json(a[-1] / 'panel/dev-summary.json', result)
        return result
    core=SimpleNamespace(prepare_panel=prepare,run_panel=run)
    h=SimpleNamespace(bind_loaded_runtime=lambda *a:({},object()),frozen_evidence=lambda _:dict(devices=['cuda:1'],training=False))
    monkeypatch.setattr(op,'load_module',lambda path,*a:core if Path(path).name=='gpu_runner.py' else h)
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(bfloat16='BF16',set_num_threads=lambda _:None,set_float32_matmul_precision=lambda _:None,
        cuda=SimpleNamespace(is_initialized=lambda:len(calls)>1,device_count=lambda:2,max_memory_allocated=lambda _:100)))
    monkeypatch.setitem(sys.modules,'transformers',SimpleNamespace(AutoModelForImageTextToText=SimpleNamespace(from_pretrained=load)))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0,1')
    state=op.run_worker(bundle,receipt['deployment_sha256'],directory)
    assert calls[1]==('load',(n.TARGET,),dict(local_files_only=True,dtype='BF16',device_map={'':'cuda:1'},attn_implementation='sdpa'))
    assert calls[-1]=='panel' and state['status']=='completed' and state['source_weights_loaded'] is False
    assert state['gold_assisted'] is True and state['scientific_transfer_success'] is False


def test_artifact_and_gpu_allocated_caps(tmp_path):
    torch=SimpleNamespace(cuda=SimpleNamespace(device_count=lambda:2,max_memory_allocated=lambda _:0))
    op.check_resources(tmp_path,torch)
    torch.cuda.max_memory_allocated=lambda i:op.MAX_ALLOCATED+int(i==1)
    with pytest.raises(ValueError,match='65GiB'):
        op.check_resources(tmp_path,torch)
    torch.cuda.max_memory_allocated=lambda _:0
    with (tmp_path/'sparse').open('wb') as stream:
        stream.truncate(op.MAX_ARTIFACTS+1)
    with pytest.raises(ValueError,match='1GiB'):
        op.check_resources(tmp_path,torch)
