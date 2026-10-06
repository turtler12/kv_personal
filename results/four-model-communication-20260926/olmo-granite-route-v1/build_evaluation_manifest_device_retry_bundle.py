"""Build an evaluation-only payload after independently accepted fixed training."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any

STUDY = Path(__file__).resolve().parent
ROOT = STUDY / 'evaluation-manifest-device-retry-v1'
TRAIN = STUDY / 'training-admission-retry-v1'
FIT = STUDY.parent / 'olmo-granite-adapter-fit-v1'
REMOTE_ROOT = Path('/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/evaluation-manifest-device-retry-v1')
REMOTE = REMOTE_ROOT / 'code-v1'
FIT_CONFIG_SHA = '6b7f792c2fa902d7f539c67490f8480ae6bfd111e384b91b31a93f6eab260230'
CAPTURE_CONFIG_SHA = '6cd841502494ef140868dcb21915e4cb25fc296606b048359569e40dee27a921'
FLAGS = {key: False for key in ('quality_certified', 'qualification_allowed',
                              'route_qualified', 'promotion_allowed', 'winner_selected')}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(local: Path, remote: Path) -> dict[str, Any]:
    if local.is_symlink() or not local.is_file():
        raise ValueError('not a regular nonsymlink file: ' + str(local))
    return {'path': str(remote), 'bytes': local.stat().st_size, 'sha256': digest(local)}


def same_content(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return left.get('bytes') == right.get('bytes') and left.get('sha256') == right.get('sha256')


def write(path: Path, value: Any) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def validate_training_acceptance(acceptance: dict[str, Any], config: dict[str, Any],
                                 config_sha: str, result: dict[str, Any], result_binding: dict[str, Any],
                                 physical: dict[str, Any], physical_binding: dict[str, Any]) -> None:
    if (acceptance.get('schema') != 'olmo-granite-route-training-independent-acceptance/v1'
            or acceptance.get('verdict') != 'ACCEPT_VALID_ROUTE_TRAINING_PHASE'
            or acceptance.get('approved') is not True
            or acceptance.get('config_sha256') != config_sha
            or not same_content(acceptance.get('result', {}), result_binding)
            or not same_content(acceptance.get('physical_closure', {}), physical_binding)
            or result.get('schema') != 'olmo-granite-route-training-result/v1'
            or result.get('config_sha256') != config_sha
            or result.get('updates') != 2048
            or result.get('evaluation_performed') is not False
            or result.get('training_performed') is not True
            or not result.get('endpoint_frozen')
            or physical.get('schema') != 'olmo-granite-route-training-physical-closure/v1'
            or physical.get('verdict') != 'PASS_ROUTE_TRAINING_PHYSICAL_CLOSURE'
            or physical.get('config', {}).get('sha256') != config_sha
            or not same_content(physical.get('result', {}), result_binding)
            or physical.get('prehash_metadata_validated') is not True
            or physical.get('new_endpoint_files_rehashed') != 1
            or physical.get('source_files_statted') != 2048
            or physical.get('strict_zero_cleanup') is not True
            or config.get('training') != {'updates': 2048, 'epochs': 1, 'cases': 2048,
                                          'objective': 'pure_kl', 'scored_tokens': 64}):
        raise ValueError('training lacks independent accepted physical closure')
    for record in (acceptance, result, physical):
        if any(record.get(key) is not value for key, value in FLAGS.items()):
            raise ValueError('training prerequisite qualification flags changed')


def inputs() -> dict[str, Any]:
    """Read only metadata; no checkpoint or source tensor is transported or opened."""
    acceptance_path = TRAIN / 'training-independent-acceptance-v1.json'
    acceptance = json.loads(acceptance_path.read_text())
    config_path = TRAIN / 'protocol-h100-v1.json'
    config = json.loads(config_path.read_text())
    result_path = TRAIN / 'retrieved-training-v1/run-v1/result.json'
    result = json.loads(result_path.read_text())
    physical_path = TRAIN / 'training-physical-closure-v1.json'
    physical = json.loads(physical_path.read_text())
    validate_training_acceptance(acceptance, config, digest(config_path), result,
                                 binding(result_path, result_path), physical,
                                 binding(physical_path, physical_path))
    if (digest(STUDY / 'protocol-h100-v1.json') != CAPTURE_CONFIG_SHA
            or digest(FIT / 'protocol-h100-v1.json') != FIT_CONFIG_SHA):
        raise ValueError('accepted prerequisite configuration changed')
    review_path = ROOT / 'evaluation-code-review-v6.json'
    review = json.loads(review_path.read_text())
    if (review.get('schema') != 'olmo-granite-route-evaluation-code-review/v1'
            or review.get('verdict') != 'APPROVE_FROZEN_EVALUATION_CODE'
            or review.get('approved') is not True
            or any(review.get(key) is not value for key, value in FLAGS.items())):
        raise ValueError('evaluation code review is not approved')
    for label, name in (('driver', 'eval_phase_manifest_device_retry.py'), ('launcher', 'launch_evaluation_manifest_device_retry.py'),
                        ('collector', 'collect_evaluation_manifest_device_retry.py'), ('operator', 'operate_evaluation_manifest_device_retry.py')):
        if not same_content(review.get(label, {}), binding(STUDY / name, STUDY / name)):
            raise ValueError('evaluation code changed after review: ' + name)
    endpoint_path = TRAIN / 'retrieved-training-v1/run-v1/training/adapter-endpoint-02048.json'
    endpoint = json.loads(endpoint_path.read_text())
    if (not same_content(result.get('endpoint', {}), binding(endpoint_path, endpoint_path))
            or endpoint.get('label') != 'endpoint-02048' or endpoint.get('step') != 2048
            or endpoint.get('checkpoint') != physical.get('endpoint')):
        raise ValueError('fixed endpoint physical binding changed')
    freeze_path = TRAIN / 'retrieved-training-v1/run-v1/training/ENDPOINT-FROZEN.json'
    freeze = json.loads(freeze_path.read_text())
    if (not same_content(result['endpoint_frozen'], binding(freeze_path, freeze_path))
            or freeze.get('schema') != 'olmo-granite-route-training-endpoint-frozen/v1'
            or freeze.get('endpoint') != result['endpoint'] or freeze.get('updates') != 2048
            or freeze.get('evaluation_observed') is not False):
        raise ValueError('endpoint was not frozen before evaluation')
    fit_physical = json.loads((STUDY / 'fit-physical-closure-v1.json').read_text())
    seeded_path = FIT / 'retrieved-v4/run-v1/training/adapter-seeded-untrained.json'
    seeded = json.loads(seeded_path.read_text())
    if (seeded.get('label') != 'seeded-untrained' or seeded.get('step') != 0
            or not same_content(fit_physical['files']['run-v1/training/adapter-seeded-untrained.json'],
                                binding(seeded_path, seeded_path))
            or fit_physical['tensor_bindings'].get(seeded['checkpoint']['path']) != seeded['checkpoint']):
        raise ValueError('original seeded-untrained physical binding changed')
    return {'training': config, 'training_result': result, 'endpoint': endpoint,
            'endpoint_path': endpoint_path, 'seeded': seeded, 'seeded_path': seeded_path,
            'acceptance_path': acceptance_path, 'result_path': result_path,
            'physical_path': physical_path, 'review_path': review_path}


def protocol(resolved: dict[str, Any]) -> dict[str, Any]:
    train = resolved['training']
    fit = json.loads((FIT / 'protocol-h100-v1.json').read_text())
    train_run = Path(train['output_root']) / 'run-v1'
    fit_run = Path(fit['output_root']) / 'run-v1'
    inherited = ('data', 'data_readiness', 'capture_acceptance', 'capture_result',
                 'capture_physical_closure', 'source_manifest', 'fit_acceptance', 'fit_result',
                 'fit_physical_closure', 'initialized_checkpoint', 'initialized_checkpoint_metadata',
                 'initialized_adapter_manifest', 'initialization_report', 'seeded_control_proof',
                 'manifest', 'plan', 'plan_approval', 'cuda', 'lock', 'models', 'dimensions')
    helper_names = ('resource_guard', 'roster_runtime', 'mesh_architectures', 'mesh_rendering',
                    'continuation_scoring', 'mesh_adapter', 'transfer_controls', 'transfer_runtime',
                    'selected_layer_training')
    helpers = {name: fit['helpers'][name] for name in helper_names}
    helpers['fit_probe'] = fit['code']['driver']
    capture_upload = json.loads((STUDY / 'upload-manifest-v1.json').read_text())
    wrong_source = capture_upload['files']['wrong-source-plan-v1.json']
    if not same_content(wrong_source, binding(STUDY / 'wrong-source-plan-v1.json', STUDY / 'wrong-source-plan-v1.json')):
        raise ValueError('frozen wrong-source plan changed')
    return {
        'schema': 'olmo-granite-route-evaluation-config/v1', 'worker_id': 'h100', 'seed': 2026100222,
        **{key: train[key] for key in inherited}, 'helpers': helpers,
        'training_acceptance': binding(resolved['acceptance_path'], REMOTE / 'training-independent-acceptance-v1.json'),
        'training_result': binding(resolved['result_path'], train_run / 'result.json'),
        'training_physical_closure': binding(resolved['physical_path'], REMOTE / 'training-physical-closure-v1.json'),
        'endpoint_checkpoint': resolved['endpoint']['checkpoint'],
        'endpoint_checkpoint_metadata': binding(resolved['endpoint_path'], train_run / 'training/adapter-endpoint-02048.json'),
        'seeded_untrained_checkpoint': resolved['seeded']['checkpoint'],
        'seeded_untrained_metadata': binding(resolved['seeded_path'], fit_run / 'training/adapter-seeded-untrained.json'),
        'wrong_source_plan': wrong_source,
        'code': {'driver': binding(STUDY / 'eval_phase_manifest_device_retry.py', REMOTE / 'eval_phase.py'),
                 'launcher': binding(STUDY / 'launch_evaluation_manifest_device_retry.py', REMOTE / 'launch_evaluation.py')},
        'output_root': str(REMOTE_ROOT / 'attempt-v1'), 'timeout_seconds': 1800, 'inner_timeout_seconds': 1680,
        'parity': {'kl_maximum': 1e-5, 'nll_delta_maximum': 1e-4, 'argmax_matches': 64},
        'tensor_budget': {'native_reference_bytes_maximum': 1 << 30, 'disk_reserve_bytes': 30 << 30},
        'flags': FLAGS,
    }


def build() -> dict[str, Any]:
    if any((ROOT / name).exists() for name in ('upload-v1', 'protocol-h100-v1.json', 'code-config-data-v1.tar.gz')):
        raise FileExistsError('evaluation payload already exists')
    resolved = inputs()
    config_path = ROOT / 'protocol-h100-v1.json'
    write(config_path, protocol(resolved))
    sources = {'eval_phase.py': STUDY / 'eval_phase_manifest_device_retry.py',
               'launch_evaluation.py': STUDY / 'launch_evaluation_manifest_device_retry.py',
               config_path.name: config_path,
               **{resolved[key].name: resolved[key]
                  for key in ('acceptance_path', 'physical_path', 'review_path')}}
    stage = ROOT / 'upload-v1'
    stage.mkdir(exist_ok=False)
    for name, path in sources.items():
        shutil.copyfile(path, stage / name)
    files = {name: binding(stage / name, REMOTE / name) for name in sources}
    manifest = {'schema': 'selected-layer-upload/v1', 'remote_directory': str(REMOTE),
                'contains_tensors': False, 'files': files}
    write(ROOT / 'upload-manifest-v1.json', manifest)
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
    parser = argparse.ArgumentParser()
    parser.parse_args()
    print(json.dumps(build(), indent=2, sort_keys=True))
