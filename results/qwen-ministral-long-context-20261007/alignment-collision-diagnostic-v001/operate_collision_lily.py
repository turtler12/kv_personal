"""Bounded alignment-collision CPU preparation and target-only DEV12 diagnostic.

No SSH, automatic queue, retry, cohort selection, training, or final evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback

ROOT = '/home/ubuntu/qwen-ministral-long-context-20261007'
HOST = 'ubuntu@68.209.73.165'
VERSION = 'alignment-collision-v001-deployment-v002'
PRIOR = ROOT + '/nq-native-operator-v002'
PRIOR_DEPLOYMENT_SHA = '0b9e6f84968ab63beca5925c66c2184a9dc8610a1915c549fe33add42352e5ec'
NATIVE_SHA = '536752d46f51f3ec04d07c1f96b47f85b3001eb02e74b4495254183579fbfbbb'
BINDING = ROOT + '/runs/nq-native-v001-lily-bind-v002-20261014T082439814280Z/cpu-bindings.json'
BINDING_SHA = '0ffb3d80a5f513d66526468a8274f2cf9bb9bd4382681ccda1f32715a4738939'
PLAN = 'ALIGNMENT-COLLISION-V001-DIAGNOSTIC-PLAN.md'
DESIGN = 'alignment-collision-diagnostic-v001/design.json'
CORE = 'alignment-collision-diagnostic-v001/diagnostic.py'
# Independently reviewed immutable diagnostic core.
CORE_SHA = 'af11276425bf625022c937a5f5a70b4c28709939bd536f990db06a8c04eced7b'
FILES = {
    PLAN: '2ef028ff0e0b463518acbe8783ad775fdbcd7ad106e47b7cab3b75951f13ea6c',
    DESIGN: 'd17c031e19c4f9ba315cc25d7e333937bd8a221903f2ee0029c54e76a1b58857',
    CORE: CORE_SHA,
    'native_helper.py': '104d54068a411498d74881128f68eb923040872f724db3dbf1f901e9db599b71',
    'nq-native-candidate-v001/contracts.py': '3767628700deb7339f263ba122dc2002772fa6312c1e883f0ec28292725d1f8b',
    'nq-native-candidate-v001/harness.py': 'b7a1b7e1f89f3a1a905ccabe7c753e777f3a09a77e2be00e800d42933dff6c65',
}
SOURCES = {'native_helper.py': 'native-reconstruction-diagnostic-v001/diagnostic.py'}
PEAK_BYTES = 65 * 1024**3
ARTIFACT_BYTES = 16 * 1024**3
ARTIFACT_OVERHEAD_RESERVE = 2 * 1024**3
TARGET_GEOMETRY = dict(num_hidden_layers=40, num_key_value_heads=8, head_dim=128, vocab_size=131072)

LIMITS = {'cpu-preflight': (600, 8 * 1024**3), 'gpu': (1800, 64 * 1024**3)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bound_json(path, expected):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and sha(path) == expected, 'bound file changed: ' + str(path))
    return json.loads(path.read_text())


def write_json(path, value, exclusive=False):
    path = Path(path)
    temp = path if exclusive else path.with_name(path.name + '.tmp')
    with temp.open('x' if exclusive else 'w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    if not exclusive:
        temp.replace(path)


def load_module(path, expected, name):
    require(sha(path) == expected, 'module bytes changed')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def native():
    n = load_module(Path(PRIOR) / 'operate_native_lily.py', NATIVE_SHA, 'collision_prior_native')
    n.verify_deployment(PRIOR, PRIOR_DEPLOYMENT_SHA)
    return n


def package(campaign, output_archive):
    campaign = Path(campaign)
    require(len(FILES[CORE]) == 64, 'diagnostic core review/freeze pending')
    payload = {name: (campaign / SOURCES.get(name, name)).read_bytes() for name in FILES}
    require(all(hashlib.sha256(payload[n]).hexdigest() == h for n, h in FILES.items()), 'frozen diagnostic/core/plan changed')
    payload['operate_collision_lily.py'] = Path(__file__).read_bytes()
    manifest = dict(version=VERSION, host=HOST, directory=ROOT + '/' + VERSION,
                    files={n: hashlib.sha256(b).hexdigest() for n, b in payload.items()},
                    prior_deployment_sha256=PRIOR_DEPLOYMENT_SHA, native_operator_sha256=NATIVE_SHA,
                    binding_path=BINDING, binding_sha256=BINDING_SHA, limits=LIMITS)
    payload['deployment.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
    with Path(output_archive).open('xb') as stream:
        with tarfile.open(fileobj=stream, mode='w') as archive:
            for name, value in sorted(payload.items()):
                entry = tarfile.TarInfo(name)
                entry.size, entry.mode, entry.mtime = len(value), 0o600, 0
                archive.addfile(entry, io.BytesIO(value))
    return dict(archive=str(output_archive), archive_sha256=sha(output_archive),
                deployment_sha256=hashlib.sha256(payload['deployment.json']).hexdigest(), manifest=manifest)


def identity(manifest, bundle):
    require(manifest.get('version') == VERSION and manifest.get('host') == HOST
            and manifest.get('directory') == str(bundle), 'deployment identity mismatch')
    require(set(manifest['files']) == set(FILES) | {'operate_collision_lily.py'}
            and all(manifest['files'].get(n) == h for n, h in FILES.items()), 'payload identity mismatch')
    require(manifest.get('prior_deployment_sha256') == PRIOR_DEPLOYMENT_SHA
            and manifest.get('native_operator_sha256') == NATIVE_SHA
            and manifest.get('binding_path') == BINDING and manifest.get('binding_sha256') == BINDING_SHA
            and manifest.get('limits') == {k: list(v) for k, v in LIMITS.items()}, 'dependency/limits mismatch')


def install(archive, archive_sha, deployment_sha, destination):
    require(str(destination) == ROOT + '/' + VERSION, 'fresh fixed destination required')
    require(sha(archive) == archive_sha, 'archive hash mismatch')
    with tarfile.open(archive) as source:
        members = source.getmembers()
        names = set(FILES) | {'operate_collision_lily.py', 'deployment.json'}
        require(len(members) == len(names) and {m.name for m in members} == names, 'archive allowlist mismatch')
        require(all(m.isfile() and m.size <= 8 * 1024**2 for m in members), 'invalid archive member')
        payload = {m.name: source.extractfile(m).read() for m in members}
    require(hashlib.sha256(payload['deployment.json']).hexdigest() == deployment_sha, 'deployment hash mismatch')
    manifest = json.loads(payload['deployment.json'])
    identity(manifest, destination)
    require(all(hashlib.sha256(payload[n]).hexdigest() == h for n, h in manifest['files'].items()), 'payload changed')
    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    for name, data in payload.items():
        path = destination / name
        path.parent.mkdir(exist_ok=True)
        with path.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    return manifest


def verify_deployment(bundle, deployment_sha):
    bundle = Path(bundle)
    require(str(bundle) == ROOT + '/' + VERSION, 'unexpected deployment directory')
    manifest = bound_json(bundle / 'deployment.json', deployment_sha)
    identity(manifest, bundle)
    for name, digest in manifest['files'].items():
        require(not (bundle / name).is_symlink() and sha(bundle / name) == digest, 'deployed payload changed')
    return manifest


def check_binding(n):
    binding = bound_json(BINDING, BINDING_SHA)
    n.validate_binding_shape(binding, PRIOR_DEPLOYMENT_SHA)
    return binding


def digest(value):
    # Exactly experiment.py's case digest, also used for token evidence.
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def normalized_answer(value):
    return ' '.join(value.strip().strip('"\'`').rstrip('.').split())


def frozen_design(bundle):
    design = bound_json(Path(bundle) / DESIGN, FILES[DESIGN])
    require(design['plan_sha256'] == FILES[PLAN] and design['repeats'] == 2
            and design['max_new_tokens'] == 64 and len(design['cases']) == 12,
            'diagnostic design mismatch')
    return design


def selected_cases(design):
    path = Path(design['remote_case_file'])
    require(path.is_file() and not path.is_symlink() and sha(path) == design['case_file_sha256'],
            'immutable complete case file changed')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    require(len(rows) == 48 and len({c['id'] for c in rows}) == 48
            and all(c['split'] == 'dev' for c in rows), 'complete DEV48 file required')
    by_id = {row['id']: row for row in rows}
    result = []
    for entry in design['cases']:
        case = by_id[entry['id']]
        require(case['budget'] == entry['budget'] and case['task'] == entry['task']
                and digest(case) == entry['case_sha256'], 'selected case changed')
        result.append(case)
    return result


def tokenize_case(case, runtime):
    source_ids, source_offsets = runtime['encode'](runtime['source_tokenizer'], case['prefix'])
    target_ids, target_offsets = runtime['encode'](runtime['target_tokenizer'], case['prefix'])
    alignment = runtime['align'](source_offsets, target_offsets)
    question = '\n\n' + case['suffix'] + '\nGive only the exact answer, with no explanation.'
    suffix = runtime['target_protocol'].suffix(
        runtime['target_tokenizer'].encode(question, add_special_tokens=False))
    source_prefix = runtime['source_protocol'].prefix(source_ids)
    target_prefix = runtime['target_protocol'].prefix(target_ids)
    require(len(target_prefix) + len(suffix) + 64 <= case['budget'], 'actual target token stream exceeds declared total budget')
    require(len(source_prefix) <= runtime['source_max_positions'], 'source requires a separately declared RoPE configuration')
    front = len(runtime['target_protocol'].front)
    facts = []
    for span in case['fact_positions']:
        start, end = span['char_start'], span['char_end']
        require(type(start) is int and type(end) is int and 0 <= start < end <= len(case['prefix']), 'invalid fact span')
        positions = [front + i for i, (left, right) in enumerate(target_offsets)
                     if left < end and right > start]
        require(positions, 'fact span has no target tokens')
        facts.append(dict(char_start=start, char_end=end, token_positions=positions))
    inputs = dict(case_id=case['id'], case_sha256=digest(case), budget=case['budget'], task=case['task'],
        prefix_ids=target_prefix, suffix_ids=suffix, alignment=alignment, front_length=front,
        source_content=len(source_ids), answer_ids=runtime['target_tokenizer'].encode(case['answer'], add_special_tokens=False),
        eos_ids=runtime['eos'], fact_token_positions=sorted({i for fact in facts for i in fact['token_positions']}))
    evidence = dict(id=case['id'], case_sha256=digest(case), budget=case['budget'], task=case['task'],
        source_prefix_ids=source_prefix, source_offsets=source_offsets, target_offsets=target_offsets,
        inputs=inputs, fact_spans=facts, source_content=len(source_ids), target_content=len(target_ids),
        source_positions=len(source_prefix), target_positions=len(target_prefix), suffix_positions=len(suffix),
        target_total_with_reserve=len(target_prefix)+len(suffix)+64,
        alignment_sha256=digest(alignment), source_prefix_sha256=digest(source_prefix),
        target_prefix_sha256=digest(target_prefix), suffix_sha256=digest(suffix), input_sha256=digest(inputs))
    # Normalize tuples to the exact representation persisted in the CPU receipt.
    return json.loads(json.dumps(evidence))


def artifact_feasibility(rows, geometry):
    """Exact retained tensor payload plus a conservative serialization/trace reserve."""
    require(geometry == TARGET_GEOMETRY, 'receiver artifact geometry changed')
    details = []
    # Two independent repetitions; raw and projected rows for every K/V layer.
    row_bytes = 2 * 2 * geometry['num_hidden_layers'] * geometry['num_key_value_heads'] * geometry['head_dim'] * 2
    for row in rows:
        inputs = row['inputs']
        alignment = inputs['alignment']
        require(all(type(i) is int and i >= 0 for i in alignment)
                and all(a <= b for a, b in zip(alignment, alignment[1:])), 'invalid feasibility alignment')
        counts = {}
        for source in alignment:
            counts[source] = counts.get(source, 0) + 1
        collisions = [size for size in counts.values() if size > 1]
        native_rows, means = sum(collisions), len(collisions)
        # Each arm retains the first logit vector and all answer+EOS forced vectors.
        logits = 2 * 3 * (1 + len(inputs['answer_ids']) + 1) * geometry['vocab_size'] * 4
        details.append(dict(case_id=row['id'], native_collision_rows=native_rows, collision_groups=means,
            native_rows_bytes=native_rows * row_bytes, projected_bf16_means_bytes=means * row_bytes,
            first_and_forced_logits_bytes=logits,
            removed_redundant_fp32_means_bytes=means * row_bytes * 2))
    payload = sum(d[k] for d in details for k in ('native_rows_bytes', 'projected_bf16_means_bytes', 'first_and_forced_logits_bytes'))
    total = payload + ARTIFACT_OVERHEAD_RESERVE
    return dict(format='collision-native-rows-and-bf16-means-v002', target_geometry=geometry,
        repeats=2, kv_kinds=2, arms=3, bf16_bytes=2, logit_dtype_bytes=4,
        cases=details, required_tensor_bytes=payload, overhead_reserve_bytes=ARTIFACT_OVERHEAD_RESERVE,
        required_with_reserve_bytes=total, limit_bytes=ARTIFACT_BYTES, fits=total <= ARTIFACT_BYTES,
        old_layout_tensor_bytes=payload + sum(d['removed_redundant_fp32_means_bytes'] for d in details))


def require_artifact_feasibility(evidence):
    require(evidence['fits'] and evidence['required_with_reserve_bytes'] <= ARTIFACT_BYTES,
            'retained diagnostic artifacts plus 2GiB reserve exceed 16GiB; GPU forbidden')


def prepare(bundle, binding, n, harness):
    from transformers import AutoConfig, AutoTokenizer, MistralCommonBackend, GenerationConfig
    modules = harness.components(binding['production_dir'], Path(PRIOR) / 'scoring')
    source = AutoTokenizer.from_pretrained(n.SOURCE, local_files_only=True)
    target = MistralCommonBackend.from_pretrained(n.TARGET, local_files_only=True)
    tokenizer_identity = n.certify_tokenizer_identity(source, target, binding)
    maximum = AutoConfig.from_pretrained(n.SOURCE, local_files_only=True).max_position_embeddings
    require(maximum == 40960, 'source configured context changed')
    config = AutoConfig.from_pretrained(n.TARGET, local_files_only=True).text_config
    geometry = {key: getattr(config, key) for key in TARGET_GEOMETRY}
    require(geometry == TARGET_GEOMETRY, 'receiver artifact geometry changed')
    eos = GenerationConfig.from_pretrained(n.TARGET, local_files_only=True).eos_token_id
    eos = [eos] if type(eos) is int else list(eos)
    require(eos and all(type(i) is int for i in eos), 'invalid original EOS IDs')
    runtime = dict(source_tokenizer=source, target_tokenizer=target,
        source_protocol=modules['chat_protocol'].ChatProtocol.build(source),
        target_protocol=modules['chat_protocol'].ChatProtocol.build(target),
        encode=modules['tokenization'].encode_with_offsets,
        align=modules['tokenization'].boundary_alignment, source_max_positions=maximum, eos=eos)
    design = frozen_design(bundle)
    cases = selected_cases(design)
    row = dict(version=design['version'], status='complete', split='dev', failures=[],
        design_sha256=FILES[DESIGN], plan_sha256=FILES[PLAN], case_file_sha256=design['case_file_sha256'],
        tokenizer_identity=tokenizer_identity, cases=[tokenize_case(c, runtime) for c in cases],
        models_loaded=False, source_weights_loaded=False, cuda_initialized=False,
        final_evaluated=False, training_updates=0, cases_dropped=False)
    row['artifact_feasibility'] = artifact_feasibility(row['cases'], geometry)
    return row, cases, runtime, modules


def validate_derivation(row, design):
    expected = dict(version=design['version'], status='complete', split='dev', failures=[],
        design_sha256=FILES[DESIGN], plan_sha256=FILES[PLAN], case_file_sha256=design['case_file_sha256'],
        models_loaded=False, source_weights_loaded=False, cuda_initialized=False,
        final_evaluated=False, training_updates=0, cases_dropped=False)
    require(all(row.get(k) == v for k, v in expected.items()), 'CPU derivation invariants failed')
    require(len(row.get('cases', [])) == 12, 'CPU panel count mismatch')
    for actual, entry in zip(row['cases'], design['cases'], strict=True):
        require(all(actual.get(k) == entry[k] for k in ('id', 'budget', 'task', 'case_sha256')), 'CPU panel identity mismatch')
        inputs = actual['inputs']
        require(actual['input_sha256'] == digest(inputs)
                and actual['alignment_sha256'] == digest(inputs['alignment'])
                and actual['source_prefix_sha256'] == digest(actual['source_prefix_ids'])
                and actual['target_prefix_sha256'] == digest(inputs['prefix_ids'])
                and actual['suffix_sha256'] == digest(inputs['suffix_ids']), 'CPU token hash mismatch')
    expected_feasibility = artifact_feasibility(row['cases'], TARGET_GEOMETRY)
    require(row.get('artifact_feasibility') == expected_feasibility, 'CPU artifact feasibility evidence changed')
    require_artifact_feasibility(expected_feasibility)
    return row


def validate_cpu(directory, deployment_sha, design):
    directory = Path(directory)
    require(directory.parent == Path(ROOT) / 'runs'
            and directory.name.startswith('alignment-collision-v001-lily-cpu-preflight-'), 'invalid CPU attempt path')
    status = json.loads((directory / 'supervisor-status.json').read_text())
    require(status.get('stage') == 'completed' and status.get('returncode') == 0, 'CPU supervisor incomplete')
    receipt = json.loads((directory / 'result/worker-receipt.json').read_text())
    expected = dict(status='completed', stage='cpu-preflight', deployment_sha256=deployment_sha,
        binding_sha256=BINDING_SHA, prior_deployment_sha256=PRIOR_DEPLOYMENT_SHA,
        models_loaded=False, source_weights_loaded=False, cuda_initialized=False)
    require(all(receipt.get(k) == v for k, v in expected.items()), 'CPU receipt binding mismatch')
    path = directory / 'result/derivation.json'
    row = validate_derivation(bound_json(path, receipt['derivation_sha256']), design)
    return path, receipt['derivation_sha256'], row


def assert_cpu_match(actual, previous):
    require(actual == previous, 'token streams/alignment differ from exact CPU receipt')


def load_helpers(bundle):
    require(not any(name in sys.modules for name in ('contracts', 'harness')), 'fresh worker/core imports required')
    core = Path(bundle) / 'nq-native-candidate-v001'
    sys.path.insert(0, str(core))
    contracts = load_module(core / 'contracts.py', FILES['nq-native-candidate-v001/contracts.py'], 'contracts')
    sys.modules['contracts'] = contracts
    harness = load_module(core / 'harness.py', FILES['nq-native-candidate-v001/harness.py'], 'collision_harness')
    return harness


def resources(panel, torch):
    sizes = sum(p.stat().st_size for p in Path(panel).rglob('*') if p.is_file())
    peaks = [torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]
    evidence = dict(artifact_bytes=sizes, peak_allocated_bytes=peaks)
    require(sizes <= ARTIFACT_BYTES, '16GiB retained artifact limit exceeded')
    require(all(p <= PEAK_BYTES for p in peaks), '65GiB per-device peak allocation limit exceeded')
    return evidence


def repeat_summary(results, panel, torch):
    require(len(results) == 24, 'complete two-repeat panel required')
    agreements = []
    losses = {str(b): [0, 0] for b in (16384, 32768)}
    for left, right in zip(results[:12], results[12:], strict=True):
        require(left['case_id'] == right['case_id'], 'repeat order differs')
        first, second = left['result'], right['result']
        arm_agreement = {}
        for arm in ('full-native', 'reconstructed-native', 'collision-projected-native'):
            a, b = first['arms'][arm], second['arms'][arm]
            same = all(a[k] == b[k] for k in ('token_ids', 'ended', 'exact', 'forced_expected_token_ids'))
            tensors = {}
            for kind in ('first_logits', 'forced_logits'):
                paths = []
                for row in (a, b):
                    artifact = row[kind]
                    path = Path(panel) / artifact['path']
                    require(path.resolve().is_relative_to(Path(panel).resolve())
                            and sha(path) == artifact['sha256'], 'repeat artifact changed')
                    paths.append(path)
                x, y = [torch.load(p, map_location='cpu', weights_only=True) for p in paths]
                tensors[kind] = bool(torch.equal(x, y))
                del x, y
            arm_agreement[arm] = dict(greedy_and_scores_equal=same, logits_equal=tensors,
                                      all_equal=same and all(tensors.values()))
        agreements.append(dict(case_id=left['case_id'], arms=arm_agreement,
            all_equal=all(a['all_equal'] for a in arm_agreement.values())))
        if first['task'] in ('lookup', 'composition'):
            for repeat, row in enumerate((first, second)):
                losses[str(row['budget'])][repeat] += int(row['arms']['reconstructed-native']['exact']
                    and not row['arms']['collision-projected-native']['exact'])
    stable = all(a['all_equal'] for a in agreements)
    supported = [b for b, counts in losses.items() if min(counts) >= 2]
    conclusion = ('material-contribution-both-budgets' if len(supported) == 2 else
                  'material-contribution-one-budget' if supported else
                  'mechanism-downranked' if all(sum(v) == 0 for v in losses.values()) else 'inconclusive')
    if not stable:
        conclusion = 'inconclusive-nonreproducible'
    return dict(repeat_agreement=agreements, all_repeats_equal=stable, hard_case_losses=losses,
                descriptive_conclusion=conclusion,
                native_integrity_gates=[r['result']['native_integrity'] for r in results],
                privileged_target_cache_intervention=True, deployable_translator=False,
                task_quality_upper_bound=False)


def compact_case(record, directory, panel):
    """Keep detailed position/cache arrays in each case's immutable core report."""
    compact = {key: record[key] for key in ('case_id', 'repeat', 'status', 'budget', 'task')}
    for key in ('error', 'resources'):
        if key in record:
            compact[key] = record[key]
    result = record.get('result', {})
    compact['arms'] = {arm: {key: row[key] for key in ('exact', 'ended', 'token_ids')}
                       for arm, row in result.get('arms', {}).items()}
    for key in ('native_integrity', 'position_integrity'):
        if key in result:
            compact[key] = result[key]
    for name in ('metrics.json', 'failure.json'):
        path = Path(directory) / name
        if path.is_file():
            compact[name.removesuffix('.json')] = dict(path=str(path.relative_to(panel)), sha256=sha(path))
    return compact


def run_panel(core, lm, rows, cases, runtime, output, native_helper, harness, torch):
    panel = Path(output) / 'panel'
    panel.mkdir(exist_ok=False)
    results, progress = [], []
    for repeat in range(2):
        for row, case in zip(rows, cases, strict=True):
            inputs = dict(row['inputs'], repeat=repeat)
            directory = panel / ('repeat-' + str(repeat)) / case['id']
            directory.parent.mkdir(exist_ok=True)
            record = dict(case_id=case['id'], repeat=repeat, status='running',
                          budget=case['budget'], task=case['task'])
            try:
                resources(panel, torch)
                def score(ids):
                    text = runtime['target_tokenizer'].decode(ids, skip_special_tokens=True).strip()
                    return dict(text=text, exact=normalized_answer(text) == normalized_answer(case['answer']))
                record['result'] = core.run_case(lm, inputs, directory,
                    native_helper=native_helper, harness_helper=harness, decode_and_score=score, artifact_root=panel)
                require(record['result'].get('status') == 'complete', 'diagnostic case did not complete')
                record.update(status='completed', resources=resources(panel, torch))
            except BaseException:
                record.update(status='failed', error=traceback.format_exc())
                results.append(record)
                progress.append(compact_case(record, directory, panel))
                write_json(Path(output) / 'panel-progress.json', dict(status='failed', cases=progress))
                raise
            results.append(record)
            progress.append(compact_case(record, directory, panel))
            write_json(Path(output) / 'panel-progress.json', dict(status='running', cases=progress))
    report = dict(status='completed', cases=progress, resources=resources(panel, torch),
        scientific_transfer_success=False, final_evaluated=False, training_updates=0,
        summary=repeat_summary(results, panel, torch))
    write_json(Path(output) / 'panel-progress.json', report)
    return report


def run_worker(bundle, deployment_sha, stage, directory, cpu_directory=None):
    output = Path(directory) / 'result'
    output.mkdir(exist_ok=False)
    state = dict(status='checking', stage=stage, deployment_sha256=deployment_sha,
        prior_deployment_sha256=PRIOR_DEPLOYMENT_SHA, binding_sha256=BINDING_SHA,
        models_loaded=False, source_weights_loaded=False, started=time.time())
    write_json(output / 'worker-receipt.json', state, True)
    try:
        require(stage in LIMITS and os.environ.get('CUDA_VISIBLE_DEVICES') == ('' if stage == 'cpu-preflight' else '0,1'), 'GPU visibility/stage mismatch')
        verify_deployment(bundle, deployment_sha)
        n = native()
        binding = check_binding(n)
        n.verify_assets(binding, PRIOR)
        harness = load_helpers(bundle)
        import torch
        torch.set_num_threads(8)
        torch.set_float32_matmul_precision('high')
        actual, cases, runtime, modules = prepare(bundle, binding, n, harness)
        require(not torch.cuda.is_initialized(), 'tokenizer preparation initialized CUDA')
        write_json(output / 'derivation.json', actual, True)
        validate_derivation(actual, frozen_design(bundle))
        state.update(derivation_sha256=sha(output / 'derivation.json'), cuda_initialized=False)
        if stage == 'gpu':
            require(cpu_directory is not None, 'GPU requires completed CPU derivation')
            _, _, previous = validate_cpu(cpu_directory, deployment_sha, frozen_design(bundle))
            assert_cpu_match(actual, previous)  # MUST precede receiver weight loading.
            require(torch.cuda.device_count() == 2, 'exact physical GPUs0/1 required')
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(n.TARGET, local_files_only=True,
                dtype=torch.bfloat16, device_map={'': 'cuda:1'}, attn_implementation='sdpa')
            state.update(models_loaded=True, cuda_initialized=torch.cuda.is_initialized())
            write_json(output / 'worker-receipt.json', state)
            lm = modules['modeling'].FrozenLM(model)
            require(Path(model.config._name_or_path).name == n.TARGET_REVISION, 'receiver revision changed')
            eos = model.generation_config.eos_token_id
            require(([eos] if type(eos) is int else list(eos)) == runtime['eos'], 'receiver EOS differs from CPU receipt')
            evidence = harness.frozen_evidence(lm)
            require(evidence['devices'] == ['cuda:1'], 'receiver placement changed')
            write_json(output / 'frozen-before.json', evidence, True)
            core = load_module(Path(bundle) / CORE, FILES[CORE], 'collision_diagnostic')
            helper = load_module(Path(bundle) / 'native_helper.py', FILES['native_helper.py'], 'collision_native_helper')
            report = run_panel(core, lm, actual['cases'], cases, runtime, output, helper, harness, torch)
            require(harness.frozen_evidence(lm) == evidence, 'receiver frozen evidence changed')
            write_json(output / 'frozen-after.json', harness.frozen_evidence(lm), True)
            state['resources'] = report['resources']
        state.update(status='completed', finished=time.time(), scientific_transfer_success=False,
                     training_updates=0, final_evaluated=False)
        write_json(output / 'worker-receipt.json', state)
        return state
    except BaseException:
        state.update(status='failed', error=traceback.format_exc(), finished=time.time(), scientific_transfer_success=False)
        try:
            write_json(output / 'worker-receipt.json', state)
        except Exception:
            pass
        raise


def admit(bundle, deployment_sha, stage, attempt, cpu_directory=None):
    bundle = Path(bundle)
    verify_deployment(bundle, deployment_sha)
    require(stage in LIMITS, 'unsupported stage')
    require(Path(attempt).name == attempt and attempt.startswith('alignment-collision-v001-lily-' + stage + '-'), 'invalid attempt')
    n = native()
    check_binding(n)
    g, base, _ = n.helpers(PRIOR)
    directory = Path(ROOT) / 'runs' / attempt
    directory.mkdir(exist_ok=False)
    receipt = dict(stage='checking', operation=stage, attempt=attempt, deployment_sha256=deployment_sha,
                   binding_sha256=BINDING_SHA, prior_deployment_sha256=PRIOR_DEPLOYMENT_SHA)
    write_json(directory / 'launch-receipt.json', receipt, True)
    fds = []
    try:
        write_json(Path(ROOT) / (VERSION + '-' + stage + '-intent.json'), receipt, True)
        if stage == 'gpu':
            require(cpu_directory is not None, 'GPU requires completed CPU derivation')
            path, digest, _ = validate_cpu(cpu_directory, deployment_sha, frozen_design(bundle))
            receipt.update(derivation_path=str(path), derivation_sha256=digest)
            locks = [Path(ROOT) / 'campaign-supervisor.lock', Path(ROOT) / 'source64-resource.lock',
                     Path('/tmp/onetriangle-gpu-0.lock'), Path('/tmp/onetriangle-gpu-1.lock')]
            fds = base['acquire_locks'](locks)
            receipt['gpu_admission'] = base['verify_empty_gpus']()
            require(g.mem_available() >= g.MIN_AVAILABLE, 'less than 48GiB host RAM available')
            receipt['locks'] = list(map(str, locks))
        command = [ROOT + '/runtime/bin/python', '-u', str(bundle / 'operate_collision_lily.py'), '_worker',
                   '--deployment-sha256', deployment_sha, '--stage', stage, '--directory', str(directory)]
        if cpu_directory is not None:
            command += ['--cpu-directory', str(cpu_directory)]
        supervisor = ['/usr/bin/python3', str(bundle / 'operate_collision_lily.py'), '_supervise', '--directory', str(directory),
                      '--descriptors', json.dumps(fds), '--command', json.dumps(command), '--stage', stage]
        receipt.update(stage='admitted', worker_command=command, supervisor_command=supervisor, limits=LIMITS[stage])
        write_json(directory / 'launch-receipt.json', receipt)
        with (directory / 'supervisor.log').open('x') as log:
            process = subprocess.Popen(supervisor, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, close_fds=True, pass_fds=tuple(fds))
        receipt.update(stage='supervisor-started', supervisor_pid=process.pid)
        write_json(directory / 'launch-receipt.json', receipt)
        return receipt
    except BaseException:
        receipt.update(stage='admission-failed', error=traceback.format_exc())
        write_json(directory / 'launch-receipt.json', receipt)
        raise
    finally:
        for fd in fds:
            os.close(fd)  # Inherited lock ownership; never explicitly unlock.


def supervise(bundle, directory, descriptors, command, stage):
    require(stage in LIMITS, 'unsupported supervisor stage')
    n = native()
    g, _, _ = n.helpers(PRIOR)
    seconds, rss = LIMITS[stage]
    return g.supervise(directory, descriptors, command, stage, seconds=seconds, rss_limit=rss)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    pack = sub.add_parser('package')
    pack.add_argument('--campaign', required=True)
    pack.add_argument('--output', required=True)
    deploy = sub.add_parser('install')
    for name in ('archive', 'archive-sha256', 'deployment-sha256'):
        deploy.add_argument('--' + name, required=True)
    launch = sub.add_parser('admit')
    for name in ('deployment-sha256', 'stage', 'attempt'):
        launch.add_argument('--' + name, required=True)
    launch.add_argument('--cpu-directory')
    work = sub.add_parser('_worker')
    for name in ('deployment-sha256', 'stage', 'directory'):
        work.add_argument('--' + name, required=True)
    work.add_argument('--cpu-directory')
    supervisor = sub.add_parser('_supervise')
    for name in ('directory', 'descriptors', 'command', 'stage'):
        supervisor.add_argument('--' + name, required=True)
    args = p.parse_args(argv)
    bundle = Path(__file__).resolve().parent
    if args.action == 'package':
        result = package(args.campaign, args.output)
    elif args.action == 'install':
        result = install(args.archive, args.archive_sha256, args.deployment_sha256, ROOT + '/' + VERSION)
    elif args.action == 'admit':
        result = admit(bundle, args.deployment_sha256, args.stage, args.attempt, args.cpu_directory)
    elif args.action == '_worker':
        result = run_worker(bundle, args.deployment_sha256, args.stage, args.directory, args.cpu_directory)
    else:
        result = supervise(bundle, args.directory, json.loads(args.descriptors), json.loads(args.command), args.stage)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
