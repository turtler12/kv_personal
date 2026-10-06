"""Collect initialization metadata and verify two new checkpoints once, in place."""
from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import time
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent
REMOTE = Path('/home/ubuntu/model-mesh-20260926/olmo-granite-selected-layer-comparison-v1/initialization-trace-retry-v1')
FLAGS = {k: False for k in ('quality_certified', 'qualification_allowed', 'route_qualified', 'promotion_allowed', 'winner_selected')}
MAPPING_SHA = '66601e8fdf7a5d3b13538c491d2ae7dc8caded580397bbc77090ad52a42c00f5'


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def identity(path: Path) -> dict[str, Any]:
    observed = path.lstat()
    require(stat.S_ISREG(observed.st_mode), 'regular file required')
    return {'path': str(path), 'bytes': observed.st_size, 'device': observed.st_dev,
            'inode': observed.st_ino, 'mtime_ns': observed.st_mtime_ns}


def binding(path: Path) -> dict[str, Any]:
    require(path.suffix in {'.json', '.jsonl', '.log', '.py'}, 'metadata/code only')
    before = identity(path)
    result = {'path': str(path), 'bytes': before['bytes'], 'sha256': sha256(path)}
    require(identity(path) == before, 'metadata changed during read')
    return result


def read(path: Path) -> dict[str, Any]:
    binding(path)
    value = json.loads(path.read_bytes())
    require(isinstance(value, dict), 'metadata object required')
    return value


def same(left: Any, right: Mapping[str, Any]) -> bool:
    return isinstance(left, Mapping) and all(left.get(k) == right.get(k) for k in ('bytes', 'sha256'))


def flags(value: Mapping[str, Any]) -> None:
    require(all(value.get(k) is v for k, v in FLAGS.items()), 'qualification flags changed')


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError('module unavailable')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def finite(value: Any) -> bool:
    if isinstance(value, (str, bool)) or value is None:
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(finite(x) for x in value)
    if isinstance(value, Mapping):
        return all(finite(x) for x in value.values())
    return False


def validate_metadata(config: Mapping[str, Any], config_sha: str, run: Path, selected: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Check scientific evidence completely before touching checkpoint bytes."""
    result = read(run / 'result.json')
    flags(result)
    require(result.get('schema') == 'olmo-granite-selected-layer-initialization-result/v1'
            and result.get('config_sha256') == config_sha
            and result.get('initialization_cases') == 16
            and result.get('mapping') == 'primary_monotone'
            and result.get('mapping_sha256') == MAPPING_SHA
            and result.get('training_performed') is False
            and result.get('dev_evaluation_performed') is False, 'result contract changed')
    init = run / 'initialization'
    before, after = read(init / 'model-before.json'), read(init / 'model-after.json')
    accepted_model = read(Path(config['accepted_target_model_manifest']['path']))
    require(same(binding(Path(config['accepted_target_model_manifest']['path'])), config['accepted_target_model_manifest'])
            and before == after == accepted_model, 'frozen model changed')
    report = read(init / 'report.json')
    flags(report)
    require(finite(report) and report.get('case_ids_sha256') == config['initializer']['case_ids_sha256']
            and report.get('mapping_sha256') == MAPPING_SHA and report.get('layers') == 40
            and report.get('ridge') == .01 and report.get('maximum_tokens') == 16384,
            'initialization report changed')
    layer_rows = [json.loads(line) for line in (init / 'layer-evidence.jsonl').read_text().splitlines() if line]
    selected.validate_initialization_evidence(layer_rows, 'primary_monotone')
    require(report.get('mapping') == list(selected.mapping_for('primary_monotone')), 'frozen map changed')
    proof = read(init / 'seeded-control-proof.json')
    flags(proof)
    require(proof.get('pre_initialization_state_equal') is True
            and proof.get('storage_aliased') is False
            and proof.get('original_normalization_preserved') is True
            and proof.get('mapping_sha256') == MAPPING_SHA
            and proof.get('seed') == config['seed'], 'seeded-control proof changed')
    metas = [read(init / name) for name in ('adapter-seeded-untrained.json', 'adapter-initialized-primary-monotone.json')]
    for meta, label in zip(metas, ('seeded-untrained', 'initialized-primary-monotone'), strict=True):
        flags(meta)
        require(meta.get('schema') == 'olmo-granite-selected-layer-initialization-checkpoint/v1'
                and meta.get('label') == label and meta.get('step') == 0
                and meta.get('seed') == config['seed'] and meta.get('dimensions') == config['dimensions']
                and meta.get('mapping') == 'primary_monotone'
                and meta.get('mapping_values') == report['mapping'], 'checkpoint metadata changed')
    require(same(result['seeded_control'], binding(init / 'adapter-seeded-untrained.json'))
            and same(result['initialized_checkpoint'], binding(init / 'adapter-initialized-primary-monotone.json')),
            'checkpoint result crosslink changed')
    for key, path in {'report': init / 'report.json', 'layer_evidence': init / 'layer-evidence.jsonl',
                      'model_before': init / 'model-before.json', 'model_after': init / 'model-after.json'}.items():
        require(same(result.get(key), binding(path)), 'result evidence crosslink changed: ' + key)
    return result, metas


def validate_raw_trace(raw: Mapping[str, Any], trace: Mapping[str, Any]) -> None:
    flags(raw)
    require(set(raw) == {'schema', 'rows', 'rows_observed', *FLAGS}
            and raw.get('schema') == 'olmo-granite-selected-layer-initialization-raw-runtime-trace/v1'
            and type(raw.get('rows_observed')) is int and raw['rows_observed'] == 16
            and isinstance(raw.get('rows'), list) and len(raw['rows']) == 16
            and raw['rows'] == trace.get('rows'), 'raw forward trace changed')


def _resource_row(
    row: Mapping[str, Any], *, cuda: Mapping[str, Any], pid: int, admission: bool, cleanup: bool = False
) -> None:
    base_keys = {
        "stage", "gpu", "host_memory", "processes", "own_bytes",
        "free_disk_bytes", "unix",
    }
    allocator_keys = {
        "allocated_bytes", "reserved_bytes", "peak_allocated_bytes",
        "peak_reserved_bytes",
    }
    if set(row) != (base_keys if admission else base_keys | allocator_keys):
        raise ValueError("resource row fields changed")
    gpu = row.get("gpu")
    host = row.get("host_memory")
    processes = row.get("processes")
    if (
        not isinstance(gpu, Mapping)
        or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
        or gpu.get("uuid") != cuda["gpu_uuid"]
        or any(type(gpu.get(key)) is not int for key in ("free_bytes", "total_bytes"))
        or not isinstance(host, Mapping)
        or set(host) != {"available_bytes", "process_rss_bytes"}
        or any(type(host.get(key)) is not int for key in host)
        or host["available_bytes"] < cuda["minimum_host_available_bytes"]
        or host["process_rss_bytes"] > cuda["process_rss_ceiling_bytes"]
        or not isinstance(processes, list)
        or any(
            not isinstance(item, Mapping)
            or set(item) != {"pid", "used_bytes"}
            or type(item["pid"]) is not int
            or type(item["used_bytes"]) is not int
            or item["used_bytes"] < 0
            for item in processes
        )
        or len({item["pid"] for item in processes}) != len(processes)
        or type(row.get("own_bytes")) is not int
        or row["own_bytes"]
        != sum(item["used_bytes"] for item in processes if item["pid"] == pid)
        or row["own_bytes"] > cuda["process_ceiling_bytes"]
        or type(row.get("free_disk_bytes")) is not int
        or row["free_disk_bytes"] < cuda["disk_reserve_bytes"]
        or isinstance(row.get("unix"), bool)
        or not isinstance(row.get("unix"), (int, float))
        or not math.isfinite(row["unix"])
    ):
        raise ValueError("resource evidence changed")
    pids = {item["pid"] for item in processes}
    if admission:
        if pids != {cuda["protected_pid"]} or row["own_bytes"] != 0:
            raise ValueError("admission process ownership changed")
        if gpu["free_bytes"] < cuda["minimum_free_bytes"]:
            raise ValueError("admission free memory changed")
        return
    if cleanup:
        if pids not in ({cuda["protected_pid"]}, {cuda["protected_pid"], pid}):
            raise ValueError("cleanup process ownership changed")
    elif pids != {cuda["protected_pid"], pid}:
        raise ValueError("active initializer owner changed")
    for key in allocator_keys:
        if type(row.get(key)) is not int or not 0 <= row[key] <= cuda["allocator_limit_bytes"]:
            raise ValueError("CUDA allocator evidence changed")
    if row["allocated_bytes"] > row["peak_allocated_bytes"] or row["reserved_bytes"] > row["peak_reserved_bytes"]:
        raise ValueError("CUDA allocator peak evidence changed")
    if cleanup and (row["allocated_bytes"] != 0 or row["reserved_bytes"] != 0):
        raise ValueError("completed resource row is not strict-zero")


def remote_collect(root: Path, installed: Mapping[str, str]) -> dict[str, Any]:
    require(root == REMOTE, 'remote root changed')
    code, attempt = root / 'code-v1', root / 'attempt-v1'
    for name, expected in installed.items():
        require(Path(name).name == name and Path(name).suffix in {'.json', '.py', '.md'}, 'installed path unsafe')
        require(not (code / name).is_symlink() and sha256(code / name) == expected, 'installed code changed')
    config_path = code / 'protocol-h100-v1.json'
    config = read(config_path)
    config_sha = installed['protocol-h100-v1.json']
    driver = load(code / 'initialize_adapter.py', 'initialization_collector_driver')
    validated = driver.validate_config(config, stat_sources=True)
    selected = load(Path(config['helpers']['selected_layer_training']['path']), 'initialization_collector_selected')
    lock_path = Path(config['lock']['path'])
    with lock_path.open('r') as lock:
        inode = os.fstat(lock.fileno())
        require((inode.st_dev, inode.st_ino) == (config['lock']['device'], config['lock']['inode']), 'original lock changed')
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        exit_row = read(attempt / 'exit.json')
        flags(exit_row)
        require(exit_row.get('returncode') == 0 and exit_row.get('child_reaped') is True
                and exit_row.get('timed_out') is False and exit_row.get('config_sha256') == config_sha
                and exit_row.get('signals_sent') == [] and exit_row.get('signals_received') == [], 'run did not complete normally')
        for key in ('pid', 'monitor_pid'):
            require(isinstance(exit_row.get(key), int) and not Path('/proc/' + str(exit_row[key])).exists(), 'owned process still alive')
        owners = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader'], text=True).splitlines()
        gpu_owners = [int(row.split(',')[1].strip()) for row in owners if row.split(',')[0].strip() == config['cuda']['gpu_uuid']]
        require(gpu_owners == [config['cuda']['protected_pid']], 'GPU ownership changed')
        require(Path('/proc/' + str(config['cuda']['protected_pid'])).exists(), 'protected service absent')
        run = attempt / 'run-v1'
        for directory in (attempt, run):
            for name in ('FAILED.json', 'error.json', 'primary-error.json', 'cleanup-error.json', 'stage-error.json'):
                require(not (directory / name).exists(), 'failure artifact present')
        require(read(run / 'cleanup.json') == {'allocated_bytes': 0, 'reserved_bytes': 0, 'strict_zero': True}, 'strict-zero cleanup failed')
        result, metas = validate_metadata(config, config_sha, run, selected)
        runtime_controls = read(run / 'runtime-controls.json')
        flags(runtime_controls)
        require(runtime_controls.get('schema') == 'olmo-granite-selected-layer-initialization-runtime-controls/v1'
                and runtime_controls.get('seed') == config['seed']
                and runtime_controls.get('deterministic_algorithms') is True
                and runtime_controls.get('cublas_workspace_config') == ':4096:8'
                and runtime_controls.get('cuda_visible_devices') == config['cuda']['gpu_uuid']
                and runtime_controls.get('tf32_matmul') is False
                and runtime_controls.get('tf32_cudnn') is False, 'runtime precision controls changed')
        resources_path = run / 'resources.jsonl'
        resources = [json.loads(line) for line in resources_path.read_text().splitlines() if line]
        stages = ['admission', 'target-model-loaded', *['initialization-source-' + str(i) for i in range(1, 17)],
                  'captures-complete', 'solve-complete', 'checkpoints-saved', 'initialization-complete', 'cleanup-complete', 'completed']
        require([row.get('stage') for row in resources] == stages, 'resource stage sequence changed')
        for index, row in enumerate(resources):
            _resource_row(row, cuda=config['cuda'], pid=exit_row['pid'], admission=index == 0, cleanup=index >= len(resources) - 2)
        trace_path = run / 'initialization/runtime-trace.json'
        trace = read(trace_path)
        flags(trace)
        require(trace.get('schema') == 'olmo-granite-selected-layer-initialization-runtime-trace/v1'
                and trace.get('prefix_forwards') == 16 and trace.get('suffix_forwards') == 0
                and isinstance(trace.get('rows'), list) and len(trace['rows']) == 16, 'forward trace inventory changed')
        report = read(run / 'initialization/report.json')
        raw_trace_path = run / 'initialization/runtime-trace-raw.json'
        validate_raw_trace(read(raw_trace_path), trace)
        require(same(result.get('raw_runtime_trace'), binding(raw_trace_path))
                and same(report.get('raw_runtime_trace'), binding(raw_trace_path)),
                'raw trace evidence crosslink changed')
        declarations = report.get('declarations')
        source_rows = validated['source']['sources']
        if not isinstance(declarations, list):
            raise ValueError('source declaration list missing')
        require(len(declarations) == 16
                and report.get('case_ids') == validated['source']['initialization_case_ids'], 'initializer source declaration order changed')
        for source, declaration, forward in zip(source_rows, declarations, trace['rows'], strict=True):
            case = validated['cases'][source['case_id']]
            ids = case['render_checks']['granite']['prefix_ids']
            require(declaration.get('case_id') == source['case_id']
                    and declaration.get('source_stat') == source['accepted_stat']
                    and declaration.get('source_tokens') == source['shape'][1]
                    and declaration.get('target_tokens') == ids['count']
                    and declaration.get('prefix_ids_sha256') == ids['sha256']
                    and forward.get('model_id') == 'granite'
                    and forward.get('process_id') == exit_row['pid']
                    and forward.get('purpose') == 'selected_layer_initialization_prefix'
                    and forward.get('cache_present') is False and forward.get('cache_seq_length') == 0
                    and forward.get('prefix_tokens_forwarded') == ids['count'] and forward.get('input_tokens') == ids['count']
                    and forward.get('used_native_prefix') is True and forward.get('generated_native_prefix') is True
                    and isinstance(declaration.get('target_batch_ids_sha256'), str)
                    and len(declaration['target_batch_ids_sha256']) == 64
                    and forward.get('input_ids_sha256') == declaration['target_batch_ids_sha256'], 'prefix-only source/target proof changed')
        for key, path in {'runtime_trace': trace_path, 'runtime_controls': run / 'runtime-controls.json',
                          'resources': resources_path, 'cleanup': run / 'cleanup.json', 'admission': run / 'admission.json'}.items():
            require(same(result.get(key), binding(path)), 'lifecycle evidence crosslink changed: ' + key)
        work = read(run / 'WORK-COMPLETE.json')
        flags(work)
        require(work.get('schema') == 'olmo-granite-selected-layer-initialization-work-complete/v1'
                and same(work.get('result'), binding(run / 'result.json')), 'completion marker changed')
        source_stats = [identity(Path(row['accepted_stat']['path'])) for row in validated['source']['sources']]
        require(source_stats == [row['accepted_stat'] for row in validated['source']['sources']], 'historical source changed')
        names = ['dispatch.json', 'monitor-launch.json', 'launch.json', 'exit.json', 'run.log', 'monitor.log']
        names += ['run-v1/' + str(path.relative_to(run)) for path in sorted(run.rglob('*')) if path.is_file() and path.suffix in {'.json', '.jsonl'}]
        require(len(names) == len(set(names)), 'duplicate metadata paths')
        files, file_bindings = {}, {}
        for name in names:
            path = attempt / name
            require(path.resolve().is_relative_to(attempt.resolve()) and not path.is_symlink(), 'metadata path escaped')
            observed = binding(path)
            require(observed['bytes'] <= 32 << 20, 'metadata exceeds collection limit')
            raw = path.read_bytes()
            require(hashlib.sha256(raw).hexdigest() == observed['sha256'], 'metadata changed during collection')
            files[name], file_bindings[name] = raw.decode(), observed
        # Both exact new filenames are admitted before the first tensor hash.
        expected_names = ('adapter-seeded-untrained.pt', 'adapter-initialized-primary-monotone.pt')
        tensor_paths = sorted(str(path.relative_to(run)) for path in run.rglob('*.pt'))
        require(tensor_paths == sorted('initialization/' + name for name in expected_names), 'unexpected tensor output inventory')
        new_stats = []
        for meta, name in zip(metas, expected_names, strict=True):
            path = run / 'initialization' / name
            before = identity(path)
            require(meta['checkpoint']['path'] == str(path) and meta['checkpoint']['bytes'] == before['bytes'], 'new checkpoint identity changed')
            new_stats.append(before)
        new_hashes = []
        for meta, before in zip(metas, new_stats, strict=True):
            path = Path(before['path'])
            digest = sha256(path)
            require(digest == meta['checkpoint']['sha256'] and identity(path) == before, 'new checkpoint bytes changed')
            new_hashes.append({**before, 'sha256': digest})
        require(source_stats == [identity(Path(row['path'])) for row in source_stats], 'historical source changed during collection')
    closure = {
        'schema': 'olmo-granite-selected-layer-initialization-physical-closure/v1',
        'verdict': 'PASS_SELECTED_LAYER_INITIALIZATION_PHYSICAL_CLOSURE', 'unix': time.time(),
        'config': binding(config_path), 'result': binding(run / 'result.json'),
        'source_files_statted': 16, 'source_stat_identities': source_stats,
        'historical_tensor_files_rehashed': 0, 'new_checkpoint_files_hashed': 2,
        'new_checkpoint_identities': new_hashes, 'metadata_files': len(files), 'files': file_bindings,
        'task_pids_absent': [exit_row['pid'], exit_row['monitor_pid']], 'original_lock_released': True,
        'protected_pid_preserved': config['cuda']['protected_pid'], 'gpu_owners': owners,
        'strict_zero_cleanup': True, 'contains_tensors': False, **FLAGS,
    }
    return {'files': files, 'closure': closure}


REMOTE_BOOTSTRAP = r'''
import hashlib,importlib.util,json,pathlib,signal,sys
root=pathlib.Path(sys.argv[1]); installed=json.loads(sys.argv[2]); path=root/'code-v1/collect_initialization.py'
if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=installed['collect_initialization.py']:raise RuntimeError('collector changed')
spec=importlib.util.spec_from_file_location('initialization_remote_collector',path)
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('collector timeout')));signal.alarm(600)
print(json.dumps(module.remote_collect(root,installed),sort_keys=True))
'''


def main() -> None:
    destination = ROOT / 'retrieved-initialization-v1'
    receipt = ROOT / 'initialization-physical-closure-v1.json'
    error = ROOT / 'initialization-collector-error-v1.json'
    require(not any(path.exists() for path in (destination, receipt, error)), 'collection already attempted')
    try:
        operate = load(ROOT / 'operate.py', 'initialization_collector_operator')
        manifest = read(ROOT / 'upload-manifest-v1.json')
        installed = {name: value['sha256'] for name, value in manifest['files'].items()}
        response = operate.transport()._remote_python('h100', REMOTE_BOOTSTRAP, [str(REMOTE), json.dumps(installed)], timeout=600)
        payload = json.loads(response.stdout)
        closure, files = payload['closure'], payload['files']
        flags(closure)
        require(closure['verdict'] == 'PASS_SELECTED_LAYER_INITIALIZATION_PHYSICAL_CLOSURE'
                and closure['source_files_statted'] == 16 and closure['historical_tensor_files_rehashed'] == 0
                and closure['new_checkpoint_files_hashed'] == 2 and closure['contains_tensors'] is False
                and set(files) == set(closure['files']), 'closure response changed')
        destination.mkdir()
        for name, content in files.items():
            path = destination / name
            require(path.resolve().is_relative_to(destination.resolve()) and path.suffix in {'.json', '.jsonl', '.log'}, 'transport path unsafe')
            raw = content.encode()
            require(same({'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}, closure['files'][name]), 'metadata transport changed')
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(raw)
        closure['collector_sha256'] = sha256(Path(__file__))
        with receipt.open('x') as stream:
            stream.write(json.dumps(closure, indent=2, sort_keys=True) + '\n')
    except BaseException as failure:
        with error.open('x') as stream:
            stream.write(json.dumps({'error_type': type(failure).__name__, 'error': str(failure),
                                     'stderr': str(getattr(failure, 'stderr', ''))[-65536:], **FLAGS}, indent=2, sort_keys=True) + '\n')
        raise
    print(json.dumps({'verdict': closure['verdict'], 'metadata_files': len(files)}))


if __name__ == '__main__':
    main()
