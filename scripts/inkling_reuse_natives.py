"""Import compatible native quality attempts into a new frozen mapper run, offline.

--sources is a JSON array of {raw, config, manifest?, token_ledger?,
deployment_receipt?} paths. Missing manifest/ledger paths use raw's existing
.manifest.json/.token-ledger.json snapshots. Each source may contain either
native arm and may be partial; failed attempts are retained. --target-raw may
supply an existing mapped-only run. Inputs are never modified. The output and
all its audit sidecars must be fresh. Continue with inkling_quality run --arm
mapped using the target config, or rescore the combined file without inference.

Optional deployment receipts are arm-keyed objects containing runtime_digest,
revision and launch_fingerprint. Matching receipts (or matching embedded
backend deployment_id) establish declared deployment identity, not independent
server attestation. Missing receipts remain explicitly unverified; existing
served-revision/prompt/token verification flags are never upgraded.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from scripts import inkling_quality as quality
from scripts.inkling_quality_tokens import validate_ledger, verify_transfer

NATIVES = ('small', 'big')
BOUNDARY_FIELDS = ('prompt_tokens', 'mapped_context_tokens', 'native_head_tokens',
                   'native_suffix_tokens', 'input_ids_sha256', 'rendered_prompt_sha256')
SCORE_FIELDS = ('score', 'correct', 'scorer', 'scorer_version', 'score_detail', 'score_error', 'rescore_key')


def read_json(path):
    return json.loads(Path(path).read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sidecar(path, suffix):
    return Path(str(path) + suffix)


def run_key(manifest, config, ledger):
    quality.validate_manifest(manifest)
    quality.validate_config(config)
    boundaries = validate_ledger(ledger, manifest)
    for arm, model in (('small', 'mini'), ('big', 'small')):
        if config['arms'][arm]['revision'] != ledger['models'][model]['revision']:
            raise ValueError(f'{arm}: model revision differs from token ledger')
    for item in manifest['items']:
        if item['context_sha256'] != quality.digest([item['context'], item.get('history', [])]):
            raise ValueError('item context hash mismatch')
        if item['input_sha256'] != quality.digest({k: item[k] for k in ('context', 'history', 'question', 'options')}):
            raise ValueError('item input hash mismatch')
        spec = manifest['provenance']['evals'][item['eval_id']]['spec']
        boundary = boundaries[item['uid']]
        if (boundary['prompt_sha256'] != quality.input_payload(item, spec)['prompt_sha256']
                or boundary['prompt_tokens'] != len(boundary['input_ids'])):
            raise ValueError('ledger prompt mismatch')
    return quality.digest([manifest['manifest_sha256'], config, ledger['ledger_sha256']]), boundaries


def deployment_evidence(arm, backend, source_receipt, target_receipt):
    left, right = source_receipt.get(arm), target_receipt.get(arm)
    if left is not None or right is not None:
        if not isinstance(left, dict) or left != right:
            raise ValueError(f'{arm}: source/target deployment receipts differ or are missing')
        if (any(not isinstance(left.get(k), str) or not left[k] for k in
                ('runtime_digest', 'revision', 'launch_fingerprint')) or left['revision'] != backend['revision']):
            raise ValueError(f'{arm}: invalid deployment receipt')
        return {'declared_deployment_verified': True, 'basis': 'matching_receipts', 'receipt': left}
    if isinstance(backend.get('deployment_id'), str) and backend['deployment_id']:
        return {'declared_deployment_verified': True, 'basis': 'matching_backend_deployment_id',
                'deployment_id': backend['deployment_id']}
    return {'declared_deployment_verified': False, 'basis': 'no_deployment_receipt',
            'limitation': 'Backend configuration matches; physical deployment identity is not attested.'}


def validate_row(row, manifest, config, ledger, boundaries, expected_key, allowed):
    items = {item['uid']: item for item in manifest['items']}
    item = items.get(row.get('uid'))
    arm = row.get('arm')
    if item is None or arm not in allowed or row.get('format') != 'inkling-quality-v1':
        raise ValueError('unknown item, unsupported row format, or forbidden import arm')
    if row.get('run_key') != expected_key:
        raise ValueError('source row run_key mismatch')
    expected = {'manifest_sha256': manifest['manifest_sha256'], 'id': item['id'], 'doc': item['doc'],
                'benchmark': item['eval_id'], 'question': item['question'], 'gold': item['gold'],
                'context_sha256': item['context_sha256'], 'backend': config['arms'][arm],
                'context_ref': f"manifest:{manifest['manifest_sha256']}#{item['uid']}",
                'token_ledger_sha256': ledger['ledger_sha256']}
    spec = manifest['provenance']['evals'][item['eval_id']]['spec']
    generation = dict(temperature=0, seed=manifest['seed'], max_tokens=spec['budget_first'])
    generation.update(config.get('generation', {}))
    boundary = boundaries[item['uid']]
    expected.update(generation=generation, prompt_sha256=boundary['prompt_sha256'],
                    requested_thinking=spec['think'] == 'on',
                    expected_token_boundary={k: boundary[k] for k in BOUNDARY_FIELDS})
    for field, value in expected.items():
        if row.get(field) != value:
            raise ValueError(f'{arm}/{item["uid"]}: {field} mismatch')
    if 'native_reuse' in row:
        raise ValueError('nested native reuse is refused; import original evidence')
    scoring = row.get('scoring_config', {})
    if 'rescore_key' in row:
        if row['rescore_key'] != quality.digest([expected_key, scoring]):
            raise ValueError('invalid source rescore_key')
    elif scoring != config.get('scoring', {}):
        raise ValueError('scoring configuration changed without rescore provenance')
    if row.get('status') not in ('ok', 'error'):
        raise ValueError('unsupported attempt status')
    if row['status'] == 'error':
        return  # Transport/malformed-response evidence stays untouched and unverified.
    response = row.get('raw_response')
    if not isinstance(response, dict) or not isinstance(response.get('text'), str):
        raise ValueError('successful attempt lacks raw response text')
    if row.get('answer_raw') != response['text']:
        raise ValueError('answer differs from preserved raw response')
    quality.final_content_response(response, row['backend'])
    if arm == 'mapped':
        quality.validate_transfer(response, row['backend'])
        verify_transfer(response['transfer'], boundary)
    observed = response['transfer'] if arm == 'mapped' else response
    for field in ('prompt_sha256', 'input_ids_sha256', 'rendered_prompt_sha256'):
        if field in observed and observed[field] != boundary[field]:
            raise ValueError(f'served {field} mismatch')
    if response.get('prompt_tokens') is not None and response['prompt_tokens'] != boundary['prompt_tokens']:
        raise ValueError('served prompt_tokens mismatch')
    served = response.get('served', {})
    for key, value in (('revision', row['backend']['revision']), ('thinking', expected['requested_thinking'])):
        if served.get(key) is not None and served[key] != value:
            raise ValueError(f'served {key} mismatch')
    verified = {'revision_verified': served.get('revision') == row['backend']['revision'],
                'thinking_verified': served.get('thinking') is not None and
                                     served['thinking'] == expected['requested_thinking'],
                'prompt_verified': observed.get('prompt_sha256') == boundary['prompt_sha256'],
                'token_ids_verified': observed.get('input_ids_sha256') == boundary['input_ids_sha256']}
    for field, observed_value in verified.items():
        if row.get(field) is True and not observed_value:
            raise ValueError(f'unsupported {field} claim')


def merge(sources, target_manifest, target_config, target_ledger, output, *, target_raw=None,
          target_receipt=None):
    """Validate everything before creating output; keep all raw input bytes in audit sidecars."""
    key, boundaries = run_key(target_manifest, target_config, target_ledger)
    target_receipt = target_receipt or {}
    rows, artifacts, provenance, successes = [], {}, [], {}

    def add(row):
        identity = row['uid'], row['arm']
        if row['status'] == 'ok':
            evidence = {k: v for k, v in row.items() if k not in ('native_reuse', 'request_elapsed_s')}
            # Different successful answers/scoring evidence for one arm/item must
            # be adjudicated explicitly. Failed retries are not conflicts.
            if identity in successes and evidence != successes[identity]:
                raise ValueError(f'conflicting successful duplicate: {identity}')
            successes[identity] = evidence
        rows.append(row)

    if not sources:
        raise ValueError('at least one native source is required')
    for number, source in enumerate(sources):
        raw = Path(source['raw'])
        manifest = read_json(source.get('manifest', sidecar(raw, '.manifest.json')))
        ledger = read_json(source.get('token_ledger', sidecar(raw, '.token-ledger.json')))
        config = read_json(source['config'])
        source_key, source_boundaries = run_key(manifest, config, ledger)
        if manifest != target_manifest or ledger != target_ledger:
            raise ValueError('source/target frozen manifest or token ledger differs')
        if config.get('generation', {}) != target_config.get('generation', {}):
            raise ValueError('source/target generation settings differ')
        receipt = read_json(source['deployment_receipt']) if source.get('deployment_receipt') else {}
        payload = raw.read_bytes()
        records = []
        for line_no, line in enumerate(payload.split(b'\n'), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            validate_row(row, manifest, config, ledger, source_boundaries, source_key, NATIVES)
            arm = row['arm']
            if config['arms'][arm] != target_config['arms'][arm]:
                raise ValueError(f'{arm}: native backend configuration differs')
            deployment = deployment_evidence(arm, config['arms'][arm], receipt, target_receipt)
            imported = copy.deepcopy(row)
            imported['run_key'] = key
            imported['native_reuse'] = {'format': 'inkling-native-reuse-v1', 'source_index': number,
                                        'source_line': line_no, 'source_file_sha256': sha(payload),
                                        'source_row_sha256': quality.digest(row), 'original_run_key': source_key,
                                        'original_rescore_key': row.get('rescore_key'),
                                        'item_sha256': quality.digest(manifest['items'][
                                            next(i for i, item in enumerate(manifest['items']) if item['uid'] == row['uid'])]),
                                        **deployment}
            if row.get('scoring_config', {}) != target_config.get('scoring', {}):
                for field in SCORE_FIELDS:
                    imported.pop(field, None)
                imported.update(score=None, correct=None, score_status='pending_rescore',
                                scoring_config=target_config.get('scoring', {}))
            elif 'rescore_key' in imported:
                imported['rescore_key'] = quality.digest([key, imported['scoring_config']])
            add(imported)
            records.append({'line': line_no, 'uid': row['uid'], 'arm': arm, 'status': row['status']})
        if not records:
            raise ValueError('native source has no attempts')
        prefix = f'.reuse-source-{number}'
        artifacts[prefix + '.jsonl'] = payload
        for suffix, value in (('.config.json', config), ('.manifest.json', manifest),
                              ('.token-ledger.json', ledger), ('.deployment.json', receipt)):
            artifacts[prefix + suffix] = json.dumps(value, ensure_ascii=False, indent=2).encode()
        provenance.append({'raw_path': str(raw.resolve()), 'raw_sha256': sha(payload),
                           'original_run_key': source_key, 'attempts': records})
    if target_raw is not None:
        payload = Path(target_raw).read_bytes()
        for line in payload.split(b'\n'):
            if line.strip():
                row = json.loads(line)
                validate_row(row, target_manifest, target_config, target_ledger, boundaries, key, ('mapped',))
                add(row)
        artifacts['.reuse-mapped-original.jsonl'] = payload
    output = Path(output)
    artifacts[''] = ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows).encode()
    for suffix, value in (('.manifest.json', target_manifest), ('.token-ledger.json', target_ledger),
                          ('.config.json', target_config), ('.deployment.json', target_receipt),
                          ('.reuse.json', {'format': 'inkling-native-reuse-v1', 'target_run_key': key,
                                           'sources': provenance, 'output_sha256': sha(artifacts['']),
                                           'importer_sha256': sha(Path(__file__).read_bytes()),
                                           'attempts': len(rows)})):
        artifacts[suffix] = json.dumps(value, ensure_ascii=False, indent=2).encode()
    if any(sidecar(output, suffix).exists() for suffix in artifacts):
        raise ValueError('output or audit sidecar already exists; choose a fresh output')
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix, payload in artifacts.items():
        with sidecar(output, suffix).open('xb') as f:
            f.write(payload)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('sources', 'target-manifest', 'target-config', 'target-token-ledger', 'output'):
        parser.add_argument('--' + arg, type=Path, required=True)
    parser.add_argument('--target-raw', type=Path)
    parser.add_argument('--target-deployment-receipt', type=Path)
    args = parser.parse_args()
    rows = merge(read_json(args.sources), read_json(args.target_manifest), read_json(args.target_config),
                 read_json(args.target_token_ledger), args.output, target_raw=args.target_raw,
                 target_receipt=read_json(args.target_deployment_receipt) if args.target_deployment_receipt else None)
    print(json.dumps({'attempts': len(rows), 'output': str(args.output), 'run_key': rows[0]['run_key']}))


if __name__ == '__main__':
    main()
