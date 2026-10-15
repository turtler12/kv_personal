"""Operator-free entry: CPU preflight or admitted bounded read-only GPU worker."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

import diagnostic as d

SOURCE_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
TARGET_REVISION = '62fe147ff09274aafff903249ac86f3e6c827a85'
SOURCE_PATH = '/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/' + SOURCE_REVISION
TARGET_PATH = '/home/ubuntu/.cache/huggingface/hub/models--mistralai--Ministral-3-14B-Instruct-2512-BF16/snapshots/' + TARGET_REVISION


def checked_json(path, expected):
    if d.sha_file(path) != expected:
        raise ValueError(f'file hash mismatch: {path}')
    return json.loads(Path(path).read_text())


def validate_bindings(binding, protocol):
    import torch
    import transformers
    for key, expected in [('source_path', SOURCE_PATH), ('target_path', TARGET_PATH)]:
        if binding[key] != expected:
            raise ValueError(f'unexpected {key}')
    if not 1 <= binding['wall_seconds'] <= 1800:
        raise ValueError('wall cap must be in 1..1800 seconds')
    if binding['python_sha256'] != d.sha_file(sys.executable):
        raise ValueError('runtime executable changed')
    if str(torch.__version__) != binding['torch_version'] or transformers.__version__ != binding['transformers_version']:
        raise ValueError('runtime version mismatch')
    runtime_files = binding['runtime_files']
    for module in (torch, transformers):
        if str(Path(module.__file__).resolve()) not in runtime_files:
            raise ValueError('missing imported runtime module hash')
    for path, expected in runtime_files.items():
        if d.sha_file(path) != expected:
            raise ValueError(f'runtime file changed: {path}')
    for side in ('source', 'target'):
        root = Path(binding[f'{side}_path'])
        expected_files = binding[f'{side}_files']
        actual = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
        if set(expected_files) != actual or 'config.json' not in actual or not any(p.endswith('.safetensors') for p in actual):
            raise ValueError(f'{side} snapshot inventory incomplete')
        for name, expected in expected_files.items():
            if d.sha_file(root / name) != expected:
                raise ValueError(f'{side} asset changed: {name}')
    target_info = checked_json(Path(binding['root']) / 'target-path.json', binding['target_path_json_sha256'])
    if target_info['path'] != TARGET_PATH or target_info['revision'] != TARGET_REVISION:
        raise ValueError('target config path/revision mismatch')
    if d.sha_file(binding['checkpoint']) != protocol['checkpoint_sha256']:
        raise ValueError('starting checkpoint changed')
    source_dir = Path(binding['production_dir']).resolve()
    for name, expected in protocol['source_files'].items():
        if d.sha_file(source_dir / name) != expected:
            raise ValueError(f'production file changed: {name}')
    # Fresh process only: refuse accidentally reused modules from another checkout.
    if any(name[:-3] in sys.modules for name in protocol['source_files']):
        raise ValueError('production modules already imported')
    sys.path.insert(0, str(source_dir))
    production = importlib.import_module('experiment')
    for name in protocol['source_files']:
        module = sys.modules.get(name[:-3])
        if module is not None and Path(module.__file__).resolve() != source_dir / name:
            raise ValueError('production import shadowed')
    if production.SOURCE_REVISION != SOURCE_REVISION or production.TARGET_REVISION != TARGET_REVISION:
        raise ValueError('production revision changed')
    production.SOURCE_PATH = SOURCE_PATH
    return production


def make_args(production, binding, output):
    return production.parse_args(['evaluate', '--root', binding['root'], '--output', str(output),
                                  '--checkpoint', binding['checkpoint'], '--mode', 'joint', '--rank', '64',
                                  '--seed', '20261016', '--chunk-size', '512', '--split', 'dev',
                                  '--cases', '6', '--evaluation-start-index', '12', '--budgets', '16384', '32768'])


def cpu_preflight(production, binding, protocol, args):
    from transformers import AutoConfig
    exp = production.Experiment.__new__(production.Experiment)
    exp.args = args
    exp.source_tokenizer = production.AutoTokenizer.from_pretrained(SOURCE_PATH, local_files_only=True)
    exp.target_tokenizer = production.MistralCommonBackend.from_pretrained(TARGET_PATH, local_files_only=True)
    exp.source_protocol = production.ChatProtocol.build(exp.source_tokenizer)
    exp.target_protocol = production.ChatProtocol.build(exp.target_tokenizer)
    exp.source = SimpleNamespace(config=AutoConfig.from_pretrained(SOURCE_PATH, local_files_only=True))
    if exp.source.config.max_position_embeddings != 40960:
        raise ValueError('source context configuration changed')
    rows = []
    for expected in protocol['cases']:
        case = exp.case('dev', expected['index'], expected['budget'])
        if case['id'] != expected['id'] or d.digest_json(case) != expected['case_hash']:
            raise ValueError('original DEV identity mismatch')
        tokens = exp.tokens(case)
        proxy, receipt = d.fact_proxy(case)
        samples = {}
        for policy in ('uniform', 'fact-mixed'):
            _, samples[policy] = production.cache_supervision_positions(
                policy, len(exp.target_protocol.front), tokens['target_prefix'],
                case=proxy if policy == 'fact-mixed' else case,
                tokenizer=exp.target_tokenizer, device='cpu')
        rows.append(dict(expected, token_stream_hash=d.digest_json(tokens), sampling=samples, sampling_proxy=receipt))
    return {'rows': rows, 'models_loaded': False, 'cuda_used': False,
            'source_config_sha256': binding['source_files']['config.json'],
            'target_config_sha256': binding['target_files']['config.json']}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('cpu-preflight', 'gpu'))
    parser.add_argument('--bindings', required=True)
    parser.add_argument('--bindings-sha256', required=True)
    parser.add_argument('--protocol-sha256', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    start = time.monotonic()
    protocol = checked_json(Path(__file__).with_name('protocol.json'), args.protocol_sha256)
    d.validate_protocol(protocol)
    binding = checked_json(args.bindings, args.bindings_sha256)
    cap = binding['wall_seconds']
    if type(cap) is not int or not 1 <= cap <= 1800:
        raise ValueError('invalid wall bound')
    def timeout(_signum, _frame):
        raise TimeoutError('diagnostic wall cap reached; no automatic retry')
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(cap)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    import torch
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision('high')
    production = validate_bindings(binding, protocol)
    out = Path(args.output)
    exp_args = make_args(production, binding, out)
    preflight = cpu_preflight(production, binding, protocol, exp_args)
    preflight.update(bindings_sha256=args.bindings_sha256, protocol_sha256=args.protocol_sha256)
    if args.mode == 'cpu-preflight':
        out.mkdir(exist_ok=False)
        (out / 'cpu-preflight.json').write_text(json.dumps(preflight, indent=2) + '\n')
    else:
        expected_preflight = checked_json(binding['cpu_preflight'], binding['cpu_preflight_sha256'])
        # GPU bindings add the receipt pointers, so original preflight binding hash differs.
        if expected_preflight['protocol_sha256'] != args.protocol_sha256 or expected_preflight['rows'] != preflight['rows']:
            raise ValueError('CPU preflight identity/sampling changed')
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0,1' or torch.cuda.device_count() != 2:
            raise ValueError('operator must admit physical GPU0/1 only')
        exp = production.Experiment(exp_args)  # creates fresh output directory
        exp.load_checkpoint()
        if str(exp.source.device) != 'cuda:0' or str(exp.target.device) != 'cuda:1' or str(next(exp.mapper.parameters()).device) != 'cuda:0':
            raise ValueError('model placement mismatch')
        d.run(exp, production, protocol, out / 'attribution', expected_preflight['rows'])
    (out / 'worker-receipt.json').write_text(json.dumps({
        'bindings_sha256': args.bindings_sha256, 'protocol_sha256': args.protocol_sha256,
        'mode': args.mode, 'elapsed_seconds': time.monotonic() - start,
        'wall_seconds': cap, 'scientific_success': False}, indent=2) + '\n')
    signal.alarm(0)


if __name__ == '__main__':
    main()
