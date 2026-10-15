"""Admit version-six native prerequisites or frozen natural development only."""
import argparse
import datetime
import hashlib
import inspect
import json
from pathlib import Path
import shlex
import subprocess
import traceback

import launch_transfer_lily as base
import launch_transfer_natural_lily as natural


def load_prepared(path):
    prepared = json.loads(path.read_text())
    expected = dict(version='src-v006', destination_host=base.HOST,
                    destination_directory=base.ROOT + '/src-v006')
    files = prepared.get('files', {})
    if any(prepared.get(key) != value for key, value in expected.items()) or set(files) != set(base.FILES):
        raise RuntimeError('unexpected version-six prepared manifest')
    for name, digest in files.items():
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise RuntimeError('invalid source hash')
        if name != 'tokenization.py' and digest != base.FILES[name]:
            raise RuntimeError('version-six payload may change only tokenization.py')
    if files['tokenization.py'] == base.FILES['tokenization.py']:
        raise RuntimeError('version-six tokenizer repair is absent')
    archive = path.parent / 'deployment-bundles/src-v006-lily.tar.gz'
    if hashlib.sha256(archive.read_bytes()).hexdigest() != prepared.get('archive_sha256'):
        raise RuntimeError('prepared archive hash mismatch')
    return prepared


def verify_boundary_proofs(audit):
    """Account for every original/donor token selection and recompute summary."""
    summary = dict(prefixes_with_source_metadata=0, prefixes_with_target_metadata=0,
                   source_metadata_tokens=0, target_metadata_tokens=0,
                   source_eligible_boundaries=0, source_ineligible_boundaries=0,
                   source_zero_selections=0, source_zero_fallback_selections=0,
                   fallback_with_ineligible_source_zero=0, nonfallback_selections_verified=0)
    proof_count = 0
    if 'error' in audit or 'traceback' in audit:
        raise RuntimeError('alignment audit contains a failure')
    for row in audit.get('cases', []):
        for arm in ('original', 'wrong_source'):
            prefix = row.get(arm, {})
            proof = prefix.get('boundary_proof', {})
            counts = {name: proof.get(name) for name in (
                'source_zero_selections', 'source_zero_fallback_selections',
                'fallback_with_ineligible_source_zero', 'nonfallback_selections_verified')}
            target_count = prefix.get('target_tokens')
            if (any(type(value) is not int or value < 0 for value in counts.values())
                    or type(target_count) is not int or target_count <= 0
                    or prefix.get('alignment_length') != target_count
                    or counts['nonfallback_selections_verified'] + counts['source_zero_fallback_selections'] != target_count
                    or not counts['fallback_with_ineligible_source_zero'] <= counts['source_zero_fallback_selections'] <= counts['source_zero_selections'] <= target_count
                    or proof.get('fallback_policy') != 'source index zero only before the first eligible shared boundary'):
                raise RuntimeError('alignment proof does not account for every token selection')
            for label in ('source', 'target'):
                evidence = proof.get(label, {})
                metadata = evidence.get('metadata_present')
                tokens = prefix.get(label + '_tokens')
                fields = {key: evidence.get(key) for key in (
                    'metadata_tokens', 'eligible_source_boundaries', 'ineligible_source_boundaries',
                    'completed_anchor_count', 'distinct_completed_anchors')}
                if (type(metadata) is not bool or type(tokens) is not int or tokens <= 0
                        or any(type(value) is not int or value < 0 for value in fields.values())
                        or fields['eligible_source_boundaries'] + fields['ineligible_source_boundaries'] != tokens
                        or fields['metadata_tokens'] != (tokens if metadata else 0)
                        or fields['completed_anchor_count'] != tokens
                        or not 0 < fields['distinct_completed_anchors'] <= tokens
                        or (not metadata and fields['ineligible_source_boundaries'] != 0)):
                    raise RuntimeError('alignment proof metadata counts are inconsistent')
                summary['prefixes_with_' + label + '_metadata'] += int(metadata)
                summary[label + '_metadata_tokens'] += fields['metadata_tokens']
                if label == 'source':
                    summary['source_eligible_boundaries'] += fields['eligible_source_boundaries']
                    summary['source_ineligible_boundaries'] += fields['ineligible_source_boundaries']
            shared = proof.get('shared_eligible_boundary_count')
            if (type(shared) is not int or not 0 <= shared <= min(
                    proof['source']['eligible_source_boundaries'], proof['target']['distinct_completed_anchors'])):
                raise RuntimeError('alignment proof shared-boundary count is inconsistent')
            if shared == 0 and counts['nonfallback_selections_verified']:
                raise RuntimeError('alignment nonfallback selections require a shared certified boundary')
            for name, count in counts.items():
                summary[name] += count
            proof_count += 1
    if proof_count != 608 or audit.get('boundary_proof_summary') != summary:
        raise RuntimeError('alignment proof summary does not match all 608 prefixes')
    return dict(prefix_proofs_verified=proof_count, boundary_proof_summary=summary)


def verify_alignment_audit(root, source_files, verifier_sha):
    path = root / 'natural-alignment-v003/verification.json'
    audit = json.loads(path.read_text())
    expected = dict(passed=True, source_version='src-v006',
                    case_counts_per_budget=dict(train=64, dev=24, final=64),
                    deployment_source_sha256=source_files,
                    frozen_file_sha256=natural.FROZEN_FILES,
                    source_revision=base.SOURCE.rsplit('/', 1)[1],
                    target_revision=base.TARGET.rsplit('/', 1)[1],
                    case_count=304, prefix_checks=608, tokenizer_offset_checks=1216,
                    outcomes_loaded_or_seen=False, model_weights_loaded=False,
                    gpu_work_performed=False, cuda_visible_devices='',
                    verifier_source_sha256=verifier_sha)
    if any(audit.get(key) != value for key, value in expected.items()):
        raise RuntimeError('supplemental alignment audit does not bind version six and frozen data')
    for key in ('passed', 'outcomes_loaded_or_seen', 'model_weights_loaded', 'gpu_work_performed'):
        if audit.get(key) is not expected[key]:
            raise RuntimeError('supplemental audit boolean mismatch')
    for key, reference in [('deployment_manifest_sha256', root / 'src-v006/deployment.json'),
                           ('prior_length_audit_sha256', root / 'natural-audit-v001/verification.json')]:
        if audit.get(key) != hashlib.sha256(reference.read_bytes()).hexdigest():
            raise RuntimeError('supplemental audit prerequisite receipt hash mismatch')
    prior = json.loads((root / 'natural-audit-v001/verification.json').read_text())
    if (prior.get('passed') is not True or prior.get('frozen_file_sha256') != natural.FROZEN_FILES
            or prior.get('source', {}).get('path') != base.SOURCE
            or prior.get('target', {}).get('path') != base.TARGET):
        raise RuntimeError('original CPU length audit binding mismatch')
    for name, digest in natural.FROZEN_FILES.items():
        frozen = root / 'natural-data-v001' / name
        if frozen.is_symlink() or not frozen.is_file() or hashlib.sha256(frozen.read_bytes()).hexdigest() != digest:
            raise RuntimeError('current frozen bundle differs from alignment audit')
    if len(audit.get('cases', [])) != 304:
        raise RuntimeError('supplemental audit does not cover all frozen cases')
    regression = audit.get('synthetic_regression', {})
    if (regression.get('passed') is not True or regression.get('cases') != 36
            or regression.get('prefix_checks') != 72 or regression.get('seed') != 20261016
            or regression.get('split') != 'dev'
            or regression.get('baseline_tokenization_sha256') != base.FILES['tokenization.py']):
        raise RuntimeError('synthetic tokenization regression is missing or unbound')
    proofs = verify_boundary_proofs(audit)
    return dict(passed=True, **proofs, alignment_audit_path=str(path),
                alignment_audit_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                source_files=source_files, frozen_file_sha256=natural.FROZEN_FILES,
                development_only=True, transfer_validated=False)


def guarded_replace(program, old, new, expected_count):
    if program.count(old) != expected_count:
        raise RuntimeError('launcher source changed; review required for ' + old)
    return program.replace(old, new)


def version_sources(config, prepared, verifier_sha):
    phase = config['phase']
    if phase == 'native':
        admission, supervisor = base.remote_sources()
    elif phase == 'natural-native':
        admission, supervisor = natural.natural_sources(config)
    else:
        raise ValueError('unsupported version-six phase')
    natural_phase = phase == 'natural-native'
    admission = guarded_replace(admission, 'src-v004', 'src-v006', 4 if natural_phase else 3)
    supervisor = guarded_replace(supervisor, 'src-v004', 'src-v006', 1)
    admission = guarded_replace(admission, 'transfer-v004-lily-cpu-preflight', 'transfer-v006-lily-cpu-preflight', 1)
    admission = guarded_replace(admission, 'native-v004-lily', 'native-v006-lily', 1)
    if natural_phase:
        admission = guarded_replace(admission, 'natural-v004-lily', 'natural-v006-lily', 1)
        admission = guarded_replace(admission, 'natural-diagnostic-', 'natural-v006-diagnostic-', 1)
    else:
        admission = guarded_replace(admission, "attempt.startswith('native-v006-lily-')",
                                    "attempt.startswith('native-v006-lily-'+V006_CONFIG['diagnostic_id']+'-')", 1)
    for old, new in [('ARCHIVE_SHA=' + repr(base.ARCHIVE_SHA), 'ARCHIVE_SHA=' + repr(prepared['archive_sha256'])),
                     ('FILES=' + repr(base.FILES) + '\n', 'FILES=' + repr(prepared['files']) + '\n')]:
        admission = guarded_replace(admission, old, new, 1)
        supervisor = guarded_replace(supervisor, old, new, 1)
    entry = '\nprint(json.dumps(admit(sys.argv[1],sys.argv[2],sys.argv[3])))\n'
    if not admission.endswith(entry):
        raise RuntimeError('admission entry changed; review required')
    admission = admission[:-len(entry)]
    admission += '\nV006_CONFIG=' + repr(config) + '\nALIGNMENT_VERIFIER_SHA=' + repr(verifier_sha) + '\n'
    # Inline only the bounded verifier, replacing module aliases with the
    # already-bound source constants, never altering deployed model code.
    verifier = inspect.getsource(verify_alignment_audit)
    verifier = verifier.replace('natural.FROZEN_FILES', 'FROZEN_FILES').replace('base.SOURCE', 'SOURCE').replace('base.TARGET', 'TARGET')
    verifier = verifier.replace("base.FILES['tokenization.py']", repr(base.FILES['tokenization.py']))
    admission += '\nFROZEN_FILES=' + repr(natural.FROZEN_FILES) + '\n' + inspect.getsource(verify_boundary_proofs) + '\n' + verifier
    admission += '''
version_previous_verify = verify_deployment
version_previous_worker = worker_command
def verify_deployment(root):
    version_previous_verify(root)
    verify_alignment_audit(root, FILES, ALIGNMENT_VERIFIER_SHA)
def worker_command(root, directory):
    audit=verify_alignment_audit(root, FILES, ALIGNMENT_VERIFIER_SHA)
    write_json(directory/'alignment-admission-audit.json', audit, exclusive=True)
    if V006_CONFIG['phase'] == 'native':
        write_json(root/('native-v006-diagnostic-'+V006_CONFIG['diagnostic_id']+'-intent.json'),
                   dict(attempt=directory.name, config=V006_CONFIG), exclusive=True)
    return version_previous_worker(root, directory)
'''
    return admission + entry, supervisor


def local_worker_command(root, directory, config):
    if config['phase'] == 'native':
        return base.worker_command(root, directory)
    return natural.natural_worker_command(root, directory, config)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('native', 'natural-native'))
    parser.add_argument('--diagnostic-id', required=True)
    parser.add_argument('--native-attempt')
    config = vars(parser.parse_args(argv))
    identifier = config['diagnostic_id']
    if (not identifier or len(identifier) > 48 or
            any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in identifier)):
        parser.error('diagnostic identifier must use lowercase letters, digits, hyphens')
    if config['phase'] == 'natural-native':
        attempt = config['native_attempt']
        if not attempt or not attempt.startswith('native-v006-lily-') or Path(attempt).name != attempt:
            parser.error('natural phase requires a version-six native attempt')
    elif config['native_attempt']:
        parser.error('native phase cannot reference a prior native prerequisite')
    here = Path(__file__).resolve().parent
    prepared = load_prepared(here / 'src-v006-lily-prepared.json')
    verifier_sha = hashlib.sha256((here / 'verify_natural_alignment.py').read_bytes()).hexdigest()
    if verifier_sha != 'e67d267931d076627a43efbc340ccc1832c0369a4ba417acb478489d382b4211':
        raise RuntimeError('reviewed supplemental verifier changed')
    prefix = 'native' if config['phase'] == 'native' else 'natural'
    attempt = prefix + '-v006-lily-' + identifier + '-' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    admission, supervisor = version_sources(config, prepared, verifier_sha)
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', base.HOST,
               shlex.join(['/usr/bin/python3', '-c', admission, base.ROOT, attempt, supervisor])]
    intent = dict(attempt=attempt, host=base.HOST, root=base.ROOT, config=config,
                  ssh_command=command, status='intent-recorded', archive_sha256=prepared['archive_sha256'],
                  files=prepared['files'], alignment_verifier_sha256=verifier_sha,
                  worker_command=local_worker_command(Path(base.ROOT), Path(base.ROOT) / 'runs' / attempt, config),
                  development_only=True, transfer_validated=False)
    intent_path = here / ('launch-transfer-v006-' + prefix + '-' + identifier + '-lily-intent.json')
    base.write_json(intent_path, intent, exclusive=True)
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=45)
        base.write_json(here / ('launch-' + attempt + '-transport.json'),
                        dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr), exclusive=True)
        result.check_returncode()
        receipt = json.loads(result.stdout)
        if receipt.get('stage') != 'supervisor-started' or not receipt.get('supervisor_pid'):
            raise RuntimeError('remote admission did not report supervisor start')
        base.write_json(here / ('launch-' + attempt + '.json'), receipt, exclusive=True)
        intent.update(status='supervisor-started', supervisor_pid=receipt['supervisor_pid'])
        print(json.dumps(receipt, indent=2))
    except BaseException:
        intent.update(status='inspect-before-retry', error=traceback.format_exc())
        raise
    finally:
        base.write_json(intent_path, intent)


if __name__ == '__main__':
    main()
