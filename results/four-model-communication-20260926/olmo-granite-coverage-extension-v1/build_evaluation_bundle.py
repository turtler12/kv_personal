"""Build the fixed coverage evaluation only after accepted extension training."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tarfile
from typing import Any

STUDY = Path(__file__).resolve().parent
ROOT = STUDY / 'evaluation-v1'
TRAIN = STUDY / 'training-v1'
BASELINE = STUDY.parent / 'olmo-granite-route-v1'
BASE_EVAL = BASELINE / 'evaluation-manifest-device-retry-v1'
REMOTE_ROOT = Path('/home/ubuntu/model-mesh-20260926/olmo-granite-coverage-extension-v1/evaluation-v1')
REMOTE = REMOTE_ROOT / 'code-v1'
TRAIN_CONFIG_SHA = 'c1ef7c4d1da4a4ea94f9181efa559157cb67525b04aed3c6bdb53aed4a293bc1'
FLAGS = {key: False for key in ('quality_certified', 'qualification_allowed',
                              'route_qualified', 'promotion_allowed', 'winner_selected')}
REVIEW_FILES = {
    'driver': 'eval_phase.py', 'launcher': 'launch_evaluation.py',
    'collector': 'collect_evaluation.py', 'operator': 'operate_evaluation.py',
    'postprocessor': 'evaluate_extension.py', 'comparator': 'compare_extension.py',
    'builder': 'build_evaluation_bundle.py',
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError('expected metadata object: ' + str(path))
    return value


def binding(local: Path, remote: Path) -> dict[str, Any]:
    if local.is_symlink() or not local.is_file() or local.suffix == '.pt':
        raise ValueError('expected regular metadata/code: ' + str(local))
    return {'path': str(remote), 'bytes': local.stat().st_size, 'sha256': digest(local)}


def same_content(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return left.get('bytes') == right.get('bytes') and left.get('sha256') == right.get('sha256')


def write(path: Path, value: Any) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def validate_training(acceptance: dict[str, Any], result: dict[str, Any],
                      physical: dict[str, Any], result_ref: dict[str, Any],
                      physical_ref: dict[str, Any]) -> None:
    if (acceptance.get('schema') != 'olmo-granite-coverage-extension-training-independent-acceptance/v1'
            or acceptance.get('verdict') != 'ACCEPT_VALID_COVERAGE_EXTENSION_TRAINING_PHASE'
            or acceptance.get('approved') is not True
            or acceptance.get('config_sha256') != TRAIN_CONFIG_SHA
            or not same_content(acceptance.get('result', {}), result_ref)
            or not same_content(acceptance.get('physical_closure', {}), physical_ref)
            or result.get('schema') != 'olmo-granite-coverage-extension-training-result/v1'
            or result.get('config_sha256') != TRAIN_CONFIG_SHA
            or result.get('training_performed') is not True
            or result.get('evaluation_performed') is not False
            or result.get('dev_source_values_loaded') is not False
            or any(result.get(k) != v for k, v in {
                'updates': 2048, 'prior_updates': 2048, 'added_updates': 2048,
                'cumulative_updates': 4096, 'optimizer_steps': 2048,
                'fresh_optimizer': True, 'optimizer_state_resumed': False}.items())
            or physical.get('schema') != 'olmo-granite-coverage-extension-training-physical-closure/v1'
            or physical.get('verdict') != 'PASS_COVERAGE_EXTENSION_TRAINING_PHYSICAL_CLOSURE'
            or physical.get('config', {}).get('sha256') != TRAIN_CONFIG_SHA
            or not same_content(physical.get('result', {}), result_ref)
            or physical.get('new_endpoint_files_rehashed') != 1
            or physical.get('source_files_statted') != 2048
            or physical.get('dev_source_files_statted') != 0
            or physical.get('source_files_rehashed') != 0
            or physical.get('starting_checkpoint_rehashed') is not False
            or physical.get('strict_zero_cleanup') is not True
            or physical.get('prehash_metadata_validated') is not True
            or physical.get('contains_tensors') is not False):
        raise ValueError('extension training is not independently accepted')
    if any(record.get(k) is not value for record in (acceptance, result, physical)
           for k, value in FLAGS.items()):
        raise ValueError('training qualification flags changed')


def inputs() -> dict[str, Any]:
    config_path = TRAIN / 'protocol-h100-v1.json'
    if digest(config_path) != TRAIN_CONFIG_SHA:
        raise ValueError('fixed training configuration changed')
    train = read(config_path)
    acceptance_path = TRAIN / 'training-independent-acceptance-v1.json'
    result_path = TRAIN / 'retrieved-training-v1/run-v1/result.json'
    physical_path = TRAIN / 'training-physical-closure-v1.json'
    acceptance, result, physical = map(read, (acceptance_path, result_path, physical_path))
    validate_training(acceptance, result, physical, binding(result_path, result_path),
                      binding(physical_path, physical_path))
    endpoint_path = TRAIN / 'retrieved-training-v1/run-v1/training/adapter-endpoint-04096.json'
    endpoint = read(endpoint_path)
    freeze_path = TRAIN / 'retrieved-training-v1/run-v1/training/ENDPOINT-FROZEN.json'
    freeze = read(freeze_path)
    if (not same_content(result.get('endpoint', {}), binding(endpoint_path, endpoint_path))
            or endpoint.get('checkpoint') != physical.get('endpoint')
            or physical.get('endpoint_stat', {}).get('path') != endpoint.get('checkpoint', {}).get('path')
            or physical.get('endpoint_stat', {}).get('bytes') != endpoint.get('checkpoint', {}).get('bytes')
            or endpoint.get('label') != 'endpoint-04096' or endpoint.get('step') != 4096
            or not same_content(result.get('endpoint_frozen', {}), binding(freeze_path, freeze_path))
            or freeze.get('endpoint') != result['endpoint']
            or freeze.get('evaluation_observed') is not False):
        raise ValueError('endpoint physical/freeze linkage changed')
    review_path = ROOT / 'evaluation-code-review-v1.json'
    review = read(review_path)
    if (review.get('schema') != 'olmo-granite-coverage-extension-evaluation-code-review/v1'
            or review.get('verdict') != 'APPROVE_FROZEN_EVALUATION_CODE'
            or review.get('approved') is not True
            or any(review.get(k) is not value for k, value in FLAGS.items())):
        raise ValueError('independent evaluation code review absent')
    for key, name in REVIEW_FILES.items():
        if not same_content(review.get(key, {}), binding(STUDY / name, STUDY / name)):
            raise ValueError('code changed after review: ' + name)
    approval_path = ROOT / 'evaluation-plan-approval-v1.json'
    approval = read(approval_path)
    if (approval.get('schema') != 'olmo-granite-coverage-extension-evaluation-plan-approval/v1'
            or approval.get('verdict') != 'APPROVE_FIXED_EXTENSION_EVALUATION'
            or approval.get('approved') is not True or approval.get('launch_approved') is not False
            or approval.get('plan_sha256') != train['plan']['sha256']
            or approval.get('data_sha256') != train['data']['sha256']
            or any(approval.get(k) is not value for k, value in FLAGS.items())):
        raise ValueError('fixed evaluation plan approval absent')
    anchor_path = ROOT / 'checkpoint-stat-identities-v1.json'
    anchor = read(anchor_path)
    if (anchor.get('schema') != 'olmo-granite-coverage-extension-evaluation-checkpoint-stat-anchors/v1'
            or anchor.get('training_physical_closure_sha256') != digest(physical_path)
            or anchor.get('historical_files_hashed') != 0
            or len(anchor.get('files', [])) != 3
            or anchor['files'][1] != physical['endpoint_stat']):
        raise ValueError('checkpoint stat anchor is not bound to accepted training')
    return dict(train=train, result=result, endpoint=endpoint, endpoint_path=endpoint_path,
                freeze_path=freeze_path, acceptance_path=acceptance_path, result_path=result_path,
                physical_path=physical_path, review_path=review_path, approval_path=approval_path,
                anchor_path=anchor_path)


def protocol(resolved: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Path]]:
    train = resolved['train']
    old = read(BASE_EVAL / 'protocol-h100-v1.json')
    data_path = STUDY / 'data-v1/cases-v1.json'
    if digest(data_path) != train['data']['sha256']:
        raise ValueError('frozen DEV data changed')
    data = read(data_path)
    wrong_path = ROOT / 'wrong-source-plan-v1.json'
    wrong = {'schema': 'olmo-granite-coverage-extension-wrong-source-plan/v1',
             'data_sha256': train['data']['sha256'],
             'resampling_helper_sha256': old['helpers']['transfer_controls']['sha256'],
             'donor_ids': data['wrong_source_ids'], 'evidence': data['wrong_source_evidence'], **FLAGS}
    if wrong_path.exists():
        if read(wrong_path) != wrong:
            raise ValueError('frozen wrong-source plan changed')
    else:
        write(wrong_path, wrong)
    inherited = ('data', 'data_readiness', 'capture_acceptance', 'capture_result',
                 'capture_physical_closure', 'source_manifest', 'manifest', 'plan',
                 'cuda', 'lock', 'models', 'dimensions')
    old_keys = ('fit_acceptance', 'fit_result', 'fit_physical_closure', 'initialization_report',
                'seeded_control_proof', 'seeded_untrained_checkpoint', 'seeded_untrained_metadata', 'helpers')
    sources = {'eval_phase.py': STUDY / 'eval_phase.py', 'launch_evaluation.py': STUDY / 'launch_evaluation.py',
               'training-independent-acceptance-v1.json': resolved['acceptance_path'],
               'training-physical-closure-v1.json': resolved['physical_path'],
               'evaluation-code-review-v1.json': resolved['review_path'],
               'evaluation-plan-approval-v1.json': resolved['approval_path'],
               'checkpoint-stat-identities-v1.json': resolved['anchor_path'],
               'wrong-source-plan-v1.json': wrong_path,
               'compare_extension.py': STUDY / 'compare_extension.py'}
    run = Path(train['output_root']) / 'run-v1'
    config = {
        'schema': 'olmo-granite-coverage-extension-evaluation-config/v1', 'worker_id': 'h100',
        'seed': 2026100222, **{k: train[k] for k in inherited}, **{k: old[k] for k in old_keys},
        'training_acceptance': binding(resolved['acceptance_path'], REMOTE / 'training-independent-acceptance-v1.json'),
        'training_result': binding(resolved['result_path'], run / 'result.json'),
        'training_physical_closure': binding(resolved['physical_path'], REMOTE / 'training-physical-closure-v1.json'),
        'baseline_training_acceptance': train['prior_training_acceptance'],
        'baseline_training_result': train['prior_training_result'],
        'baseline_training_physical_closure': train['prior_training_physical_closure'],
        'baseline_evaluation_acceptance': train['prior_evaluation_acceptance'],
        'baseline_evaluation_physical_closure': train['prior_evaluation_physical_closure'],
        'current_endpoint_checkpoint': train['starting_checkpoint'],
        'current_endpoint_metadata': train['starting_checkpoint_metadata'],
        'extended_endpoint_checkpoint': resolved['endpoint']['checkpoint'],
        'extended_endpoint_metadata': binding(resolved['endpoint_path'], run / 'training/adapter-endpoint-04096.json'),
        'endpoint_frozen': binding(resolved['freeze_path'], run / 'training/ENDPOINT-FROZEN.json'),
        'accepted_target_model_manifest': train['accepted_target_model_manifest'],
        'checkpoint_stat_identities': binding(resolved['anchor_path'], REMOTE / 'checkpoint-stat-identities-v1.json'),
        'wrong_source_plan': binding(wrong_path, REMOTE / 'wrong-source-plan-v1.json'),
        'comparator': binding(STUDY / 'compare_extension.py', REMOTE / 'compare_extension.py'),
        'plan_approval': binding(resolved['approval_path'], REMOTE / 'evaluation-plan-approval-v1.json'),
        'code': {'driver': binding(STUDY / 'eval_phase.py', REMOTE / 'eval_phase.py'),
                 'launcher': binding(STUDY / 'launch_evaluation.py', REMOTE / 'launch_evaluation.py')},
        'output_root': str(REMOTE_ROOT / 'attempt-v1'), 'timeout_seconds': 1800, 'inner_timeout_seconds': 1680,
        'parity': {'kl_maximum': 1e-5, 'nll_delta_maximum': 1e-4, 'argmax_matches': 64},
        'tensor_budget': {'native_reference_bytes_maximum': 1 << 30, 'disk_reserve_bytes': 30 << 30},
        'flags': FLAGS,
    }
    spec = importlib.util.spec_from_file_location('extension_eval_builder_driver', STUDY / 'eval_phase.py')
    if spec is None or spec.loader is None:
        raise ValueError('evaluation driver unavailable')
    driver = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = driver
    spec.loader.exec_module(driver)
    if set(config) != driver.TOP_KEYS:
        raise ValueError('evaluation configuration inventory differs from driver')
    return config, sources


def build() -> dict[str, Any]:
    if any((ROOT / name).exists() for name in ('upload-v1', 'protocol-h100-v1.json', 'code-config-data-v1.tar.gz')):
        raise FileExistsError('evaluation payload already exists')
    resolved = inputs()
    config, sources = protocol(resolved)
    config_path = ROOT / 'protocol-h100-v1.json'
    write(config_path, config)
    sources[config_path.name] = config_path
    stage = ROOT / 'upload-v1'
    stage.mkdir(exist_ok=False)
    for name, path in sources.items():
        shutil.copyfile(path, stage / name)
    files = {name: binding(stage / name, REMOTE / name) for name in sources}
    write(ROOT / 'upload-manifest-v1.json', {'schema': 'selected-layer-upload/v1',
          'remote_directory': str(REMOTE), 'contains_tensors': False, 'files': files})
    archive = ROOT / 'code-config-data-v1.tar.gz'
    with archive.open('xb') as file, gzip.GzipFile(fileobj=file, mode='wb', mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w|') as tar:
            for name in files:
                info = tar.gettarinfo(str(stage / name), arcname=name)
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ''
                with (stage / name).open('rb') as stream:
                    tar.addfile(info, stream)
    return {'config': binding(config_path, REMOTE / config_path.name),
            'manifest': binding(ROOT / 'upload-manifest-v1.json', REMOTE_ROOT / 'upload-manifest-v1.json'),
            'archive': binding(archive, REMOTE_ROOT / archive.name)}


if __name__ == '__main__':
    argparse.ArgumentParser().parse_args()
    print(json.dumps(build(), indent=2, sort_keys=True))
