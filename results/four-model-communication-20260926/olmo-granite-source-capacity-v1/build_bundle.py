"""Build one immutable code-only OLMo source-feasibility payload."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any

ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = Path('/home/ubuntu/model-mesh-20260926/olmo-granite-source-capacity-v1')
REMOTE = REMOTE_ROOT / 'code-v1'
HELPERS = ROOT.parent / 'phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1'
REMOTE_HELPERS = Path('/home/ubuntu/model-mesh-20260926/phi-granite-selected-layer-comparison-v1-admission-retry-v1/code-v1')
PINS = {
    'roster_runtime.py': '37f493adfbc76700ff21bf97f85d616b02f108a6782869cb0923b7a18ff1f96b',
    'resource_guard.py': '87ecf028e85006b4462868a558b6a65fbaa4a7280e6fc6dd019c236afb8d2079',
    'transfer_runtime.py': '050f4420748e76afcf77503c95a4bab7731e8293df906ca79d1149295754072e',
    'mesh_architectures.py': '21422064c47aa9c8616365ada997199973da93a4d8c915b353bcb75359ce7ed6',
    'mesh_rendering.py': '267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded',
    'continuation_scoring.py': 'f3de16243bf61fec81465c0919f27c0eabbe0eba0c705a4c0f1c4671533936cb',
    'roster-manifest-v1.json': 'a7c43d9e492ab035dc117283650b34b4b742a9a843de06c2d1f3418b7d7006a3',
    'cases-v1.json': '4a7dec2fd5f1fc533b451fc86745c763a4c7f456cd18c6407edafe3f4c66d54b',
}
EXPECTED = [('wikitext-train-ca21834163d182b21a43a66d', 199),
            ('wikitext-train-2c8cf2deedf40d22dc7c5a5d', 315),
            ('wikitext-train-437b778c7b709b81713b9918', 402),
            ('wikitext-train-c0ab49320a3fd6cb02adf251', 639)]


def binding(path: Path, remote: Path) -> dict[str, Any]:
    return {'path': str(remote), 'bytes': path.stat().st_size,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def write(path: Path, value: Any) -> None:
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def selected_cases(payload: dict[str, Any]) -> list[dict[str, Any]]:
    selected = []
    if len(payload['cases']) != 2112:
        raise ValueError('capacity inventory count changed')
    for bucket in ('approximately-256', 'approximately-512'):
        rows = [c for c in payload['cases'] if c['study_split'] == 'training'
                and c['split'] == 'train' and c['prefix_bucket'] == bucket]
        rows.sort(key=lambda c: (c['render_checks']['olmo2']['prefix_tokens'], c['article_sha256'], c['id']))
        for boundary, case in (('shortest', rows[0]), ('longest', rows[-1])):
            selected.append({'case_id': case['id'], 'bucket': bucket, 'boundary': boundary,
                             'prefix_tokens': case['render_checks']['olmo2']['prefix_tokens'],
                             'article_sha256': case['article_sha256'],
                             'target_ids_sha256': case['render_checks']['olmo2']['target_ids']['sha256']})
    if [(c['case_id'], c['prefix_tokens']) for c in selected] != EXPECTED:
        raise ValueError('prospective boundary selection changed')
    return selected


def build() -> dict[str, Any]:
    for name, pin in PINS.items():
        if hashlib.sha256((HELPERS / name).read_bytes()).hexdigest() != pin:
            raise ValueError('historical helper/input changed: ' + name)
    plan = binding(ROOT / 'PLAN.md', REMOTE / 'PLAN.md')
    if plan['sha256'] != '032d84cffed1c0110d98c76fdfd4d35dc449c8082a9855fae3034837c618da0b':
        raise ValueError('approved prospective plan changed')
    approval = ROOT / 'prospective-plan-approval-v1.json'
    if hashlib.sha256(approval.read_bytes()).hexdigest() != 'b9fbe94411cc144d013c0f43f41f9f595a6555783938800b43bfcfaa1e4fdf6a':
        raise ValueError('prospective approval changed')
    config = {
        'schema': 'olmo-granite-source-capacity-config/v1', 'worker_id': 'h100', 'seed': 2026100221,
        'helpers': {Path(name).stem: binding(HELPERS / name, REMOTE_HELPERS / name)
                    for name in PINS if name.endswith('.py')},
        'data': binding(HELPERS / 'cases-v1.json', REMOTE_HELPERS / 'cases-v1.json'),
        'manifest': binding(HELPERS / 'roster-manifest-v1.json', REMOTE_HELPERS / 'roster-manifest-v1.json'),
        'plan': plan,
        'code': {'driver': binding(ROOT / 'source_feasibility.py', REMOTE / 'source_feasibility.py'),
                 'launcher': binding(ROOT / 'launch_probe.py', REMOTE / 'launch_probe.py')},
        'cuda': {'device': 'cuda:0', 'gpu_uuid': 'GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e',
                 'protected_pid': 68068, 'minimum_free_bytes': 50 << 30,
                 'allocator_limit_bytes': 44 << 30, 'process_ceiling_bytes': 43 << 30,
                 'disk_reserve_bytes': 30 << 30, 'minimum_host_available_bytes': 64 << 30,
                 'process_rss_ceiling_bytes': 64 << 30},
        'lock': {'path': '/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock',
                 'device': 64769, 'inode': 30718008},
        'output_root': str(REMOTE_ROOT / 'attempt-v1'), 'timeout_seconds': 600,
        'cases': selected_cases(json.loads((HELPERS / 'cases-v1.json').read_bytes())),
        'model': {'alias': 'olmo2',
                  'identity': 'allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84',
                  'artifact_manifest_sha256': '450cd11eddc2eaf4285a0b89c58f5588bd348bef68ea0c53aef4c8f69e023400',
                  'checkpoint_load_dtype': 'float16', 'execution_dtype': 'float32', 'attention': 'eager'},
        'thresholds': {'roundtrip_key_nrmse_maximum': 1e-5,
                       'roundtrip_key_maximum_absolute_error_to_reference_rms_maximum': 1e-4,
                       'continuation_mean_kl_maximum': 1e-5,
                       'continuation_absolute_mean_target_nll_delta_maximum': 1e-4,
                       'continuation_argmax_matches': 64,
                       'repeat_prefix_cache_bit_identical': True, 'repeat_full_logits_bit_identical': True},
        'projections': {'cohort_cases': 2112, 'maximum_prefix_tokens': 1024,
                        'serialization_allowance': 1.10, 'maximum_seconds': 21600,
                        'disk_reserve_bytes': 30 << 30},
        'flags': {name: False for name in ('quality_certified', 'qualification_allowed',
                                         'route_qualified', 'promotion_allowed', 'winner_selected')},
    }
    config_path = ROOT / 'protocol-h100-v1.json'
    write(config_path, config)
    stage = ROOT / 'upload-v1'
    stage.mkdir(exist_ok=False)
    names = ['PLAN.md', 'prospective-plan-approval-v1.json', 'source_feasibility.py',
             'launch_probe.py', 'protocol-h100-v1.json']
    for name in names:
        shutil.copyfile(ROOT / name, stage / name)
    manifest = {'schema': 'selected-layer-upload/v1', 'remote_directory': str(REMOTE),
                'contains_tensors': False,
                'files': {name: binding(stage / name, REMOTE / name) for name in names}}
    write(ROOT / 'upload-manifest-v1.json', manifest)
    archive = ROOT / 'code-config-data-v1.tar.gz'
    with archive.open('xb') as file, gzip.GzipFile(fileobj=file, mode='wb', mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w|') as tar:
            for name in names:
                info = tar.gettarinfo(str(stage / name), arcname=name)
                info.mtime = 0
                info.uid = info.gid = 0
                info.uname = info.gname = ''
                with (stage / name).open('rb') as stream:
                    tar.addfile(info, stream)
    return {'config': binding(config_path, REMOTE / config_path.name),
            'manifest': binding(ROOT / 'upload-manifest-v1.json', REMOTE_ROOT / 'upload-manifest-v1.json'),
            'archive': binding(archive, REMOTE_ROOT / archive.name)}


if __name__ == '__main__':
    print(json.dumps(build(), sort_keys=True))
