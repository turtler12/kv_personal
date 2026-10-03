"""Locked, hash-bound launcher for a non-scientific CUDA training pilot."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path('/home/ubuntu/model-mesh-20260926')
PILOT_ROOT = ROOT / 'cuda-training-pilot-v1'
SCHEMA = 'cuda-training-pilot/v1'
BASE_PLAN_SHA = '094a4a5d36037afbabcef4d821f6899c39dde99da5943c3ee66cfd576c19fdda'
BASE_REVIEW_SHA = '9ce2b8fa5de3345f91a756cbc4684aca84aeecf174160fadd346092e69f9c13d'
BASE_DRIVER_SHA = '5f5ce8e3dcf3a86b4d8e2918a4ef64014866fb10248b95b73589c0a15f13c8e7'
CODE = {'PLAN.md', 'pilot_driver.py', 'test_pilot_driver.py', 'pilot_runtime.py',
        'test_pilot_runtime.py', 'schedule_contract.py', 'test_schedule_contract.py',
        'launch_remote_v1.py'}
PILOT_CORE_FILES = frozenset({
    'mesh_acceptance.py', 'mesh_adapter.py', 'mesh_architectures.py',
    'mesh_campaign.py', 'mesh_data.py', 'mesh_evaluation.py', 'mesh_freeze.py',
    'mesh_manifest.py', 'mesh_mixer.py', 'mesh_receiver.py', 'mesh_rendering.py',
    'mesh_sender.py', 'mesh_transport.py',
})
PARENT_CHECKPOINT_SHA = '222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137'
DEVELOPMENT_CASE_IDS = [
    'mesh-comparison-16-1582b8bf9dcaed3873df4c40',
    'mesh-lookup-16-11d1a0a1fa38bebfabc1f237',
    'mesh-prose-16-18bac10982e311d6c1a3880e',
    'mesh-relation-16-0bef5bb40e9ecaf8876441fc',
    'wikitext-dev-00ad668b46c3a584e486f0a5',
    'wikitext-dev-01339488cb31c5aa02abea47',
    'wikitext-dev-01850c6c7583ef2bdc80b505',
    'wikitext-dev-02f77baafd35b679353f10b8',
]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write_new(path: Path, value: Any) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def check(record: dict[str, Any]) -> Path:
    if set(record) != {'path', 'sha256', 'bytes'}:
        raise ValueError('bound input needs exactly path, sha256, bytes')
    path = Path(record['path'])
    if (not path.is_absolute() or path.is_symlink() or not path.is_file()
            or not path.resolve().is_relative_to(ROOT)):
        raise ValueError('bound input is not a regular approved-root file')
    if path.stat().st_size != record['bytes'] or sha(path) != record['sha256']:
        raise ValueError(f'bound input changed: {path}')
    return path


def load(name: str, path: Path) -> Any:
    if name in sys.modules:
        raise ValueError(f'module already loaded: {name}')
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f'cannot load {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _validate_partial_inventory(p: dict[str, Any], inventory: dict[str, Any]) -> None:
    schedule = read(Path(p['bindings']['schedule_contract']['path']))
    train_root = Path(p['arguments']['source_capture']).resolve()
    dev_root = Path(p['arguments']['dev_source_capture']).resolve()
    train_cases_path = Path(p['bindings']['train_cases']['path']).resolve()
    dev_cases_path = Path(p['bindings']['dev_cases']['path']).resolve()
    if (Path(p['arguments']['cases']).resolve() != train_cases_path
            or train_cases_path != train_root / 'cases.json'
            or dev_cases_path != dev_root / 'cases.json'):
        raise ValueError('capture case binding path changed')
    train_cases, dev_cases = read(train_cases_path), read(dev_cases_path)
    train_index, dev_index = read(train_root / 'index.json'), read(dev_root / 'index.json')
    if (not isinstance(train_cases, list) or len(train_cases) != 1536
            or not isinstance(dev_cases, list) or len(dev_cases) != 384
            or not isinstance(train_index, list) or len(train_index) != 1536
            or not isinstance(dev_index, list) or len(dev_index) != 384):
        raise ValueError('capture metadata inventory count changed')
    train_ids = [case.get('id') for case in train_cases]
    dev_ids = [case.get('id') for case in dev_cases]
    train_indexed = {row.get('case_id'): row for row in train_index}
    dev_indexed = {row.get('case_id'): row for row in dev_index}
    if (len(set(train_ids)) != 1536 or len(set(dev_ids)) != 384
            or set(train_ids) != set(train_indexed) or set(dev_ids) != set(dev_indexed)
            or len(train_indexed) != 1536 or len(dev_indexed) != 384):
        raise ValueError('capture cases and index universes changed')
    train_schedule = schedule.get('schedule')
    dev_schedule = schedule.get('evaluation_inventory')
    if (not isinstance(train_schedule, list) or len(train_schedule) != 64
            or not isinstance(dev_schedule, list) or len(dev_schedule) != 8):
        raise ValueError('bound pilot schedule inventory changed')
    train_expected = {row.get('case_id') for row in train_schedule} | {train_ids[0]}
    dev_expected = {row.get('case_id') for row in dev_schedule}
    if (len(train_expected) != 65 or len(dev_expected) != 8
            or not train_expected.issubset(train_indexed)
            or not dev_expected.issubset(dev_indexed)
            or p['pilot'].get('development_case_ids') != [row.get('case_id') for row in dev_schedule]):
        raise ValueError('selected pilot case inventory changed')
    for name, path, count in (
            ('cases', train_cases_path, 1536), ('development_cases', dev_cases_path, 384)):
        record = schedule.get(name, {})
        if (record.get('sha256') != sha(path) or record.get('bytes') != path.stat().st_size
                or record.get('count') != count):
            raise ValueError('schedule case binding changed')
    groups = inventory.get('groups')
    expected_groups = {'train': (train_expected, 1536), 'dev': (dev_expected, 384)}
    if not isinstance(groups, dict) or set(groups) != set(expected_groups):
        raise ValueError('partial source groups changed')
    for name, (expected_ids, metadata_count) in expected_groups.items():
        group = groups[name]
        if (group.get('metadata_cases') != metadata_count
                or group.get('staged_tensor_count') != len(expected_ids)
                or group.get('complete_original_metadata_preserved') is not True
                or group.get('required_staged_case_ids') != sorted(expected_ids)):
            raise ValueError('partial source group inventory changed')
    records = inventory.get('files')
    if not isinstance(records, list) or len(records) != 85:
        raise ValueError('partial source file count changed')
    listed = {Path(record['path']).resolve(): record for record in records}
    if len(listed) != len(records):
        raise ValueError('duplicate partial source file')
    expected_paths = {
        root / filename
        for root in (train_root, dev_root)
        for filename in ('config.json', 'cases.json', 'index.json', 'DONE.json')
    }
    expected_paths |= {
        Path(p['bindings'][name]['path']).resolve()
        for name in ('schedule_contract', 'original_train_config',
                     'prerequisite_review', 'prerequisite_release')
    }
    for root, indexed, selected in (
            (train_root, train_indexed, train_expected),
            (dev_root, dev_indexed, dev_expected)):
        for case_id in selected:
            row = indexed[case_id]
            relative = Path(str(row.get('file')))
            tensor = (root / relative).resolve()
            if (relative.is_absolute() or '..' in relative.parts
                    or tensor.parent != (root / 'tensors').resolve()
                    or listed.get(tensor, {}).get('sha256') != row.get('tensor_sha256')):
                raise ValueError('selected source tensor binding changed')
            expected_paths.add(tensor)
    if set(listed) != expected_paths:
        raise ValueError('partial source file closure changed')


def validate(protocol_path: Path, review_path: Path | None) -> dict[str, Any]:
    p = read(protocol_path)
    if (p.get('schema') != SCHEMA or p.get('training_allowed') is not True
            or any(p.get(k) is not False for k in ('quality_certified', 'promotion_allowed',
                                                  'scientific_ablation', 'network_allowed'))
            or set(p.get('code_files', {})) != CODE):
        raise ValueError('pilot protocol scope or code closure changed')
    for group in ('bindings', 'code_files', 'core_files'):
        for record in p[group].values():
            check(record)
    pinned = {'base_plan': BASE_PLAN_SHA, 'base_review': BASE_REVIEW_SHA,
              'base_driver': BASE_DRIVER_SHA}
    if any(p['bindings'][name]['sha256'] != value for name, value in pinned.items()):
        raise ValueError('frozen CUDA prerequisite changed')
    if Path(p['code_files']['pilot_driver.py']['path']).resolve() != Path(__file__).resolve():
        raise ValueError('active driver differs from bound code')
    if p.get('output') != str(PILOT_ROOT / 'cuda-v2'):
        raise ValueError('pilot output location changed')
    base = read(Path(p['bindings']['base_plan']['path']))
    if set(p['core_files']) != set(base['execution_files']):
        raise ValueError('frozen core inventory changed')
    if any(r['sha256'] != base['execution_files'][n]['sha256']
           for n, r in p['core_files'].items()):
        raise ValueError('pilot changed frozen scientific core')
    release = read(Path(p['bindings']['prerequisite_release']['path']))
    previous = read(Path(p['bindings']['prerequisite_review']['path']))
    if (release.get('gpu_lane_released') is not True or previous.get('verdict') != 'OKAY'
            or previous.get('evaluation_valid') is not True
            or previous.get('quality_certified') is not False):
        raise ValueError('prerequisite evidence is not accepted and released')
    inventory = read(Path(p['bindings']['source_inventory']['path']))
    if (inventory.get('schema') != 'cuda-training-pilot-partial-inputs/v1'
            or inventory.get('full_capture_copied') is not False):
        raise ValueError('partial source inventory scope changed')
    paths = []
    for record in inventory['files']:
        paths.append(check(record).resolve())
    if len(paths) != len(set(paths)):
        raise ValueError('duplicate partial source file')
    _validate_partial_inventory(p, inventory)
    if review_path is not None:
        review = read(review_path)
        if (review.get('verdict') != 'OKAY' or review.get('protocol_file_sha256') != sha(protocol_path)
                or review.get('code_files') != p['code_files']
                or review.get('core_files') != p['core_files']
                or review.get('quality_certified') is not False):
            raise ValueError('launch review is not bound to this protocol')
    return p


def runtime_plan(base: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    plan = copy.deepcopy(base)
    inherited = {
        key: plan.pop(key) for key in
        ('source_capture', 'max_new_tokens', 'selection_path', 'tokenization_path', 'protocol_path')
        if key in plan
    }
    plan['schema'] = SCHEMA + '/runtime'
    plan['parent_plan_sha256'] = base['plan_sha256']
    plan['training_allowed'] = True
    plan['pilot'] = protocol['pilot']
    plan['max_new_tokens'] = protocol['arguments']['max_new_tokens']
    plan['source_capture'] = {
        'schema': 'cuda-training-pilot-staged-source/v1',
        'source_inventory': protocol['bindings']['source_inventory'],
        'train_tensor_count': 65, 'development_tensor_count': 8,
        'source_model_loaded': False,
    }
    plan['inherited_diagnostic_metadata'] = inherited
    plan['schedule_contract'] = protocol['bindings']['schedule_contract']
    plan['bindings']['schedule_helper'] = protocol['code_files']['schedule_contract.py']
    plan['execution_files'] = protocol['core_files']
    plan.pop('plan_sha256')
    plan['plan_sha256'] = hashlib.sha256(json.dumps(
        plan, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return plan


def arguments(protocol: dict[str, Any], output: Path) -> argparse.Namespace:
    values = dict(protocol['arguments'])
    for key in ('manifest', 'cases', 'source_capture', 'dev_source_capture', 'checkpoint',
                'target_capture', 'dev_target_capture'):
        if values.get(key) is not None:
            values[key] = Path(values[key])
    values['output'] = output / 'training'
    return argparse.Namespace(**values)


def _load_frozen_core(
    original: Any, names: tuple[str, ...], records: dict[str, Any]
) -> dict[str, Any]:
    """Validate the reviewed 13-file closure, then import the frozen runtime seven."""
    if set(records) != PILOT_CORE_FILES:
        raise ValueError('frozen pilot core binding set changed')
    validated: dict[str, tuple[Path, dict[str, Any]]] = {}
    for key in sorted(PILOT_CORE_FILES):
        record = records.get(key)
        if not isinstance(record, dict):
            raise ValueError(f'invalid frozen core binding: {key}')
        validated[key] = (check(record), record)
    import_keys = {f'{name}.py' for name in names}
    if not import_keys.issubset(PILOT_CORE_FILES):
        raise ValueError('frozen runtime core order left the reviewed closure')
    normalized = {
        key: {'path': str(validated[key][0]), 'sha256': validated[key][1]['sha256']}
        for key in import_keys
    }
    return original._load_bound_modules(names, normalized)


def validate_result(result: dict[str, Any], output: Path) -> None:
    if (result.get('schema') != 'cuda-training-pilot-runtime/v2/result'
            or any(result.get(k) is not False for k in
                   ('quality_certified', 'promotion_allowed', 'training_ablation_allowed'))):
        raise ValueError('runtime result claim scope changed')
    evidence = output / 'pilot-runtime-evidence.json'
    if (result.get('evidence') != str(evidence.resolve())
            or result.get('evidence_sha256') != sha(evidence)
            or result.get('training_rows_sha256') != sha(output / 'training/training.jsonl')
            or result.get('initial_checkpoint_sha256') != sha(output / 'training/initial.pt')
            or result.get('endpoint_checkpoint_sha256') != sha(output / 'training/step-00064.pt')):
        raise ValueError('runtime result artifact binding changed')
    audit = read(evidence)
    if (audit.get('schema') != 'cuda-training-pilot-runtime/v2'
            or audit.get('execution_only') is not True
            or audit.get('updates') != 64 or audit.get('query_objectives') != 218
            or audit.get('development_evaluations') != 2
            or audit.get('update_memory_events') != 64
            or any(audit.get(k) is not False for k in
                   ('quality_certified', 'promotion_allowed', 'training_ablation_allowed',
                    'scientific_ablation', 'optimizer_resume', 'best_checkpoint_usable'))):
        raise ValueError('runtime evidence scope or execution counts changed')
    domain = audit.get('forward_domain')
    if not isinstance(domain, dict):
        raise ValueError('runtime cache gradient evidence missing')
    required_counts = ('cached_gradient_calls', 'mapped_training_calls',
                       'teacher_training_calls', 'cache_connected_tensors', 'cache_total_tensors')
    if any(type(domain.get(key)) is not int or domain[key] <= 0 for key in required_counts):
        raise ValueError('runtime cache gradient counts changed')
    if (any(domain[key] != 218 for key in required_counts[:3])
            or domain['cache_connected_tensors'] != domain['cache_total_tensors']
            or domain['cache_total_tensors'] < 2 * domain['cached_gradient_calls']
            or domain['cache_total_tensors'] % 2):
        raise ValueError('runtime cache gradient coverage changed')
    for key, filename, result_key in (
            ('training_rows', 'training.jsonl', 'training_rows_sha256'),
            ('initial_checkpoint', 'initial.pt', 'initial_checkpoint_sha256'),
            ('endpoint_checkpoint', 'step-00064.pt', 'endpoint_checkpoint_sha256')):
        record = audit.get(key, {})
        artifact = output / 'training' / filename
        if (record.get('path') != str(artifact.resolve())
                or record.get('bytes') != artifact.stat().st_size
                or record.get('sha256') != sha(artifact)
                or record.get('sha256') != result[result_key]):
            raise ValueError(f'runtime evidence artifact crosslink changed: {key}')
    initial = audit['initial_checkpoint']
    endpoint = audit['endpoint_checkpoint']
    query_objective = {
        'schema': 'mesh-equal-query-mean/v1', 'queries_per_prefix': 8,
        'query_reduction': 'equal_query_mean', 'prefix_mse_applications_per_step': 1,
        'mapped_graph_recomputed_per_query': True,
        'online_teacher_recomputed_per_query': True,
    }
    if (audit['training_rows'].get('rows') != 64
            or initial.get('step') != 0 or endpoint.get('step') != 64
            or initial.get('mse_weight') != .02 or endpoint.get('mse_weight') != .02
            or initial.get('parent_checkpoint_sha256') != PARENT_CHECKPOINT_SHA
            or endpoint.get('parent_checkpoint_sha256') != PARENT_CHECKPOINT_SHA
            or initial.get('query_objective') != query_objective
            or endpoint.get('query_objective') != query_objective
            or initial.get('state_manifest') != audit.get('initial_adapter_manifest')
            or endpoint.get('state_manifest') == initial.get('state_manifest')):
        raise ValueError('runtime evidence endpoint changed')
    arguments = audit.get('arguments')
    case_ids = arguments.get('development_case_ids') if isinstance(arguments, dict) else None
    smokes = audit.get('smoke_evaluations')
    if (case_ids != DEVELOPMENT_CASE_IDS
            or not isinstance(smokes, list) or len(smokes) != 2):
        raise ValueError('runtime smoke inventory changed')
    for smoke, step in zip(smokes, (0, 64), strict=True):
        rows_path = output / 'training' / f'dev-step-{step:05d}.jsonl'
        summary_path = output / 'training' / f'dev-step-{step:05d}-summary.json'
        row_record, summary_record = smoke.get('rows', {}), smoke.get('summary', {})
        if (smoke.get('step') != step or smoke.get('case_ids') != case_ids
                or smoke.get('subset_only') is not True
                or smoke.get('development_screen') is not False
                or smoke.get('qualification_allowed') is not False
                or row_record.get('path') != str(rows_path.resolve())
                or row_record.get('bytes') != rows_path.stat().st_size
                or row_record.get('sha256') != sha(rows_path)
                or row_record.get('count') != 8
                or summary_record.get('path') != str(summary_path.resolve())
                or summary_record.get('bytes') != summary_path.stat().st_size
                or summary_record.get('sha256') != sha(summary_path)):
            raise ValueError('runtime smoke artifact crosslink changed')
        rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
        summary = read(summary_path)
        if ([row.get('case_id') for row in rows] != case_ids
                or summary.get('pilot_subset_only') is not True
                or summary.get('pilot_development_case_ids') != case_ids
                or summary.get('quality_certified') is not False
                or summary.get('promotion_allowed') is not False):
            raise ValueError('runtime smoke content changed')
    cleanup = result.get('final_cleanup', {})
    if (cleanup.get('event') != 'final_cleanup' or cleanup.get('strict_zero_required') is not True
            or cleanup.get('allocated_after_cublas_clear') != 0):
        raise ValueError('strict final cleanup was not verified')


def run(protocol_path: Path, review_path: Path) -> None:
    protocol = validate(protocol_path, review_path)
    output = Path(protocol['output'])
    if output.exists():
        raise ValueError('refusing to reuse an existing pilot output')
    base = load('pilot_prerequisite_driver', Path(protocol['bindings']['base_driver']['path']))
    _api, old_plan, _review, original, device = base._validated_context(
        Path(protocol['bindings']['base_plan']['path']),
        Path(protocol['bindings']['base_review']['path']))
    plan = runtime_plan(old_plan, protocol)
    lock = original._acquire_lock(plan)
    created = False
    try:
        admission = device.admission(plan, output, allow_self=False)
        output.mkdir(parents=True, exist_ok=False)
        created = True
        write_new(output / 'RUN.json', {'schema': SCHEMA + '/run', 'pid': os.getpid(),
                  'started_unix': time.time(), 'protocol_sha256': sha(protocol_path),
                  'runtime_plan_sha256': plan['plan_sha256'], 'admission': admission,
                  'quality_certified': False, 'promotion_allowed': False})
        write_new(output / 'runtime-plan.json', plan)
        controls = device.configure_torch(plan)
        import torch
        torch.set_num_threads(8)
        torch.manual_seed(20260926)
        core = _load_frozen_core(original, original.CORE_ORDER, protocol['core_files'])
        runtime = load('pilot_execution_runtime', Path(protocol['code_files']['pilot_runtime.py']['path']))
        _config, manifest = device._validate_runtime_views(plan)
        args = arguments(protocol, output)
        cases = read(args.cases)
        result = runtime.run_pilot(output, plan, core['mesh_campaign'], device, manifest, cases, args)
        validate_result(result, output)
        write_new(output / 'result.json', result)
        memory = output / 'cuda-memory.jsonl'
        if not memory.is_file() or not memory.stat().st_size:
            raise ValueError('CUDA memory evidence missing')
        write_new(output / 'DONE.json', {'schema': SCHEMA + '/complete', 'pid': os.getpid(),
                  'finished_unix': time.time(), 'protocol_sha256': sha(protocol_path),
                  'result_sha256': sha(output / 'result.json'), 'memory_evidence_sha256': sha(memory),
                  'precision_controls': controls, 'quality_certified': False,
                  'promotion_allowed': False, 'scientific_ablation': False})
    except BaseException as error:
        if created:
            write_new(output / 'FAILED.json', {'schema': SCHEMA + '/failed', 'pid': os.getpid(),
                      'finished_unix': time.time(), 'error_type': type(error).__name__,
                      'error': str(error), 'quality_certified': False, 'promotion_allowed': False})
        raise
    finally:
        lock.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    if args.validate_only:
        p = validate(args.protocol, args.review)
        print(json.dumps({'schema': SCHEMA + '/preflight', 'protocol_sha256': sha(args.protocol),
                          'bound_code': len(p['code_files']), 'bound_core': len(p['core_files']),
                          'torch_imported': 'torch' in sys.modules, 'gpu_started': False}))
    else:
        if args.review is None:
            parser.error('--review is required for execution')
        run(args.protocol, args.review)


if __name__ == '__main__':
    main()
