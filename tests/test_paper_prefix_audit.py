import importlib.util
import json
from pathlib import Path


path = Path(__file__).parents[1] / 'research/paper_replication/audit_prefix_splits.py'
spec = importlib.util.spec_from_file_location('paper_prefix_audit', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_reasoning_boundary_cannot_conceal_cross_split_input_overlap(tmp_path):
    rows = [{'id': 'train', 'split': 'train', 'prefix': 'same<|im_start|>assistant\n'},
            {'id': 'dev', 'split': 'dev',
             'prefix': 'same<|im_start|>assistant\n<think>\n\n</think>\n\n'}]
    file = tmp_path / 'data.jsonl'
    file.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    result = module.audit(file)
    assert not result['pass']
    assert result['pairs']['train__dev']['unique_overlap'] == 1


def test_reuse_within_training_stream_is_allowed(tmp_path):
    rows = [{'id': str(index), 'split': 'train', 'prefix': 'same'} for index in range(2)]
    rows.append({'id': 'dev', 'split': 'dev', 'prefix': 'different'})
    file = tmp_path / 'data.jsonl'
    file.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    assert module.audit(file)['pass']
