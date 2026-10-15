"""Tokenizer-only admission evidence for the fixed paired training experiment."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path('/home/ubuntu/qwen-ministral-long-context-20261007')
OUT = ROOT / 'fact-supervision-cpu-v007'
SOURCE = '/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218'
TARGET = '/home/ubuntu/.cache/huggingface/hub/models--mistralai--Ministral-3-14B-Instruct-2512-BF16/snapshots/62fe147ff09274aafff903249ac86f3e6c827a85'

def write(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)

result = dict(passed=False, version='src-v007', source=SOURCE, target=TARGET,
              gpu_work_performed=False, weights_loaded=False, cases=[],
              started_at=time.time(), pid=os.getpid(), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
              verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
try:
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    manifest = json.loads((ROOT / 'src-v007/deployment.json').read_text())
    result['files'] = manifest['files']
    for name, expected in result['files'].items():
        assert hashlib.sha256((ROOT / 'src-v007' / name).read_bytes()).hexdigest() == expected
    design_bytes = (ROOT / 'fact-supervision-v007-design-preregistered.json').read_bytes()
    assert hashlib.sha256(design_bytes).hexdigest() == manifest['design_sha256']
    design = json.loads(design_bytes)
    assert design['training_indices_each'] == [188, 251] and design['fresh_dev_indices'] == [12, 35]
    result['design_sha256'] = manifest['design_sha256']
    sys.path.insert(0, str(ROOT / 'src-v007'))
    import torch
    import transformers
    from transformers import AutoTokenizer, MistralCommonBackend
    from chat_protocol import ChatProtocol
    from experiment import Experiment, cache_supervision_positions
    torch.set_num_threads(2)
    assert not torch.cuda.is_available()
    result['torch'], result['transformers'] = torch.__version__, transformers.__version__
    source = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True)
    target = MistralCommonBackend.from_pretrained(TARGET, local_files_only=True)
    source_config = json.loads((Path(SOURCE) / 'config.json').read_text())
    target_config = json.loads((Path(TARGET) / 'config.json').read_text())
    result['source_max_positions'] = source_config['max_position_embeddings']
    result['source_config_sha256'] = hashlib.sha256((Path(SOURCE) / 'config.json').read_bytes()).hexdigest()
    result['target_config_sha256'] = hashlib.sha256((Path(TARGET) / 'config.json').read_bytes()).hexdigest()
    exp = Experiment.__new__(Experiment)
    exp.args = SimpleNamespace(seed=20261016)
    exp.source_tokenizer, exp.target_tokenizer = source, target
    exp.source_protocol, exp.target_protocol = ChatProtocol.build(source), ChatProtocol.build(target)
    exp.source = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=source_config['max_position_embeddings']))
    for index in range(188, 252):
        for budget in (16384, 32768):
            case = exp.case('train', index, budget)
            tokens = exp.tokens(case)
            front = len(exp.target_protocol.front)
            uniform, control = cache_supervision_positions('uniform', front, tokens['target_prefix'], device='cpu')
            assert torch.equal(uniform, torch.linspace(front, len(tokens['target_prefix']) - 1, steps=128).long())
            mixed, treatment = cache_supervision_positions('fact-mixed', front, tokens['target_prefix'],
                                                          case=case, tokenizer=target, device='cpu')
            assert len(mixed) == 128 and treatment['fact_sample_count'] == 64 and treatment['uniform_sample_count'] == 64
            assert treatment['supervised_fact_count'] == (2 if case['task'] == 'composition' else 1)
            assert sum(f['sample_count'] for f in treatment['facts']) == 64
            assert max(f['sample_count'] for f in treatment['facts']) - min(f['sample_count'] for f in treatment['facts']) <= 1
            assert all(front <= i < len(tokens['target_prefix']) for i in mixed.tolist())
            assert all(set(f['positions']) <= set(f['eligible_positions']) for f in treatment['facts'])
            record = dict(id=case['id'], case_hash=hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest(),
                          budget=budget, index=index, task=case['task'], source_positions=tokens['source_positions'],
                          target_positions=tokens['target_positions'], target_suffix_tokens=len(tokens['suffix']),
                          uniform=control, treatment=treatment)
            result['cases'].append(record)
            if len(result['cases']) % 8 == 0:
                write(OUT / 'progress.json', dict(pid=os.getpid(), completed=len(result['cases']), total=128,
                                               time=time.time(), gpu_work_performed=False, weights_loaded=False))
    assert len({r['id'] for r in result['cases']}) == len({r['case_hash'] for r in result['cases']}) == 128
    result.update(passed=True, training_cases_verified=128, uniform_matches_original=True,
                  all_fact_spans_covered=True, all_case_identities_unique=True, completed_at=time.time())
except BaseException:
    result.update(error=traceback.format_exc(), completed_at=time.time())
    raise
finally:
    write(OUT / 'verification.json', result)
    write(ROOT / 'transfer-v007-lily-cpu-preflight.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'cases'}), flush=True)
