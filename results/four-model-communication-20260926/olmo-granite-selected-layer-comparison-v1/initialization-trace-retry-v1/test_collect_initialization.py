"""Corrupted completed-run evidence must fail before checkpoint content is read."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


collector = load(HERE / 'collect_initialization.py', 'initializer_collector_tested')
selected = load(HERE.parent / 'selected_layer_training.py', 'initializer_selected_tested')


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value))


def completed_metadata(tmp_path: Path):
    init = tmp_path / 'initialization'
    init.mkdir()
    mapping = list(selected.mapping_for('primary_monotone'))
    accepted_model = tmp_path / 'accepted-model.json'
    write(accepted_model, {'unchanged': True})
    config = {'seed': 2026100222, 'dimensions': selected.DIMENSIONS,
              'initializer': {'case_ids_sha256': 'case-order'},
              'accepted_target_model_manifest': collector.binding(accepted_model)}
    for name in ('model-before.json', 'model-after.json'):
        write(init / name, {'unchanged': True})
    report = {'case_ids_sha256': 'case-order', 'mapping_sha256': collector.MAPPING_SHA,
              'mapping': mapping, 'layers': 40, 'ridge': .01, 'maximum_tokens': 16384,
              **collector.FLAGS}
    write(init / 'report.json', report)
    rows = [{'arm': 'primary_monotone', 'mapping_sha256': collector.MAPPING_SHA,
             'layer': index, 'source_layer': source, 'ridge': .01,
             'backward_error_maximum': 1e-10, 'finite': True,
             'objective_no_worse_than_zero_with_1e_10_tolerance': True, 'backward_error': 1e-16}
            for index, source in enumerate(mapping)]
    (init / 'layer-evidence.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    write(init / 'seeded-control-proof.json', {
        'pre_initialization_state_equal': True, 'storage_aliased': False,
        'original_normalization_preserved': True, 'mapping_sha256': collector.MAPPING_SHA,
        'seed': config['seed'], **collector.FLAGS})
    metas = []
    for label in ('seeded-untrained', 'initialized-primary-monotone'):
        meta = {'schema': 'olmo-granite-selected-layer-initialization-checkpoint/v1',
                'label': label, 'step': 0, 'seed': config['seed'], 'dimensions': config['dimensions'],
                'mapping': 'primary_monotone', 'mapping_values': mapping,
                'checkpoint': {'path': str(init / ('adapter-' + label + '.pt')), 'bytes': 8, 'sha256': 'unread'}, **collector.FLAGS}
        write(init / ('adapter-' + label + '.json'), meta)
        metas.append(meta)
    result = {'schema': 'olmo-granite-selected-layer-initialization-result/v1',
              'config_sha256': 'config-bytes', 'initialization_cases': 16,
              'mapping': 'primary_monotone', 'mapping_sha256': collector.MAPPING_SHA,
              'training_performed': False, 'dev_evaluation_performed': False,
              'seeded_control': collector.binding(init / 'adapter-seeded-untrained.json'),
              'initialized_checkpoint': collector.binding(init / 'adapter-initialized-primary-monotone.json'),
              **{key: collector.binding(init / name) for key, name in [('report', 'report.json'), ('layer_evidence', 'layer-evidence.jsonl'), ('model_before', 'model-before.json'), ('model_after', 'model-after.json')]},
              **collector.FLAGS}
    write(tmp_path / 'result.json', result)
    return config, result


def test_valid_metadata_does_not_require_checkpoint_bytes(tmp_path):
    config, expected = completed_metadata(tmp_path)
    result, metas = collector.validate_metadata(config, 'config-bytes', tmp_path, selected)
    assert result == expected and len(metas) == 2
    assert not list(tmp_path.rglob('*.pt'))


@pytest.mark.parametrize('corruption', ['map', 'solver', 'model', 'dev', 'quality'])
def test_invalid_completed_evidence_rejected_before_tensor_read(tmp_path, corruption):
    config, result = completed_metadata(tmp_path)
    if corruption in {'dev', 'quality'}:
        result['dev_evaluation_performed' if corruption == 'dev' else 'quality_certified'] = True
        write(tmp_path / 'result.json', result)
    elif corruption == 'model':
        write(tmp_path / 'initialization/model-after.json', {'unchanged': False})
    else:
        path = tmp_path / 'initialization/layer-evidence.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]['source_layer' if corruption == 'map' else 'backward_error'] = 4 if corruption == 'map' else 1e-5
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises((ValueError, selected.SelectedLayerTrainingError)):
        collector.validate_metadata(config, 'config-bytes', tmp_path, selected)
    assert not list(tmp_path.rglob('*.pt'))


def test_actual_gpu_resource_rows_replay_and_reject_foreign_owner():
    historical = HERE.parent / 'calibration-v1/retrieved-calibration-v1/run-v1/resources.jsonl'
    config = json.loads((HERE.parent / 'calibration-v1/protocol-h100-v1.json').read_bytes())
    rows = [json.loads(line) for line in historical.read_text().splitlines()]
    for i, row in enumerate(rows):
        collector._resource_row(row, cuda=config['cuda'], pid=485753, admission=i == 0, cleanup=i == len(rows) - 1)
    bad = dict(rows[1], processes=[*rows[1]['processes'], {'pid': 999999, 'used_bytes': 1}])
    with pytest.raises(ValueError, match='owner'):
        collector._resource_row(bad, cuda=config['cuda'], pid=485753, admission=False)


def test_actual_gpu_resource_rows_reject_allocator_overage():
    historical = HERE.parent / 'calibration-v1/retrieved-calibration-v1/run-v1/resources.jsonl'
    config = json.loads((HERE.parent / 'calibration-v1/protocol-h100-v1.json').read_bytes())
    row = json.loads(historical.read_text().splitlines()[1])
    row['peak_allocated_bytes'] = config['cuda']['allocator_limit_bytes'] + 1
    with pytest.raises(ValueError, match='allocator'):
        collector._resource_row(row, cuda=config['cuda'], pid=485753, admission=False)


def test_actual_producer_checkpoint_and_metadata_writers_match_collector(tmp_path):
    """Real CPU serialization seam; tiny tensors are fixtures, not GPU evidence."""
    import torch

    producer = load(HERE / 'initialize_adapter.py', 'initializer_writer_boundary')
    roster = load(HERE.parent.parent / 'phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1/roster_runtime.py', 'initializer_roster_boundary')
    config, result = completed_metadata(tmp_path)
    init = tmp_path / 'initialization'
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(producer.SEED)
        adapter = torch.nn.Linear(4, 4)
        torch.manual_seed(producer.SEED)
        control = torch.nn.Linear(4, 4)
    proof = producer.seeded_control_proof(adapter, control, torch, selected)
    (init / 'seeded-control-proof.json').unlink()
    producer.write(init / 'seeded-control-proof.json', proof)
    for label, model, key in [('seeded-untrained', control, 'seeded_control'),
                               ('initialized-primary-monotone', adapter, 'initialized_checkpoint')]:
        checkpoint = init / ('adapter-' + label + '.pt')
        metadata = producer.save_checkpoint(checkpoint, model, label, torch, roster, selected)
        metadata_path = checkpoint.with_suffix('.json')
        metadata_path.unlink()
        result[key] = producer.write(metadata_path, metadata)
        stored = torch.load(checkpoint, map_location='cpu', weights_only=True)
        assert stored['mapping_values'] == list(selected.mapping_for('primary_monotone'))
        assert metadata['checkpoint']['sha256'] == collector.sha256(checkpoint)
    (tmp_path / 'result.json').unlink()
    producer.write(tmp_path / 'result.json', result)
    observed, checkpoints = collector.validate_metadata(config, 'config-bytes', tmp_path, selected)
    assert observed == result and len(checkpoints) == 2
    assert not torch.cuda.is_initialized()


def test_raw_trace_requires_all_ordered_hook_rows():
    import copy
    module = collector
    rows = [{'input_ids_sha256': str(i), 'cache_present': False} for i in range(16)]
    raw = {'schema': 'olmo-granite-selected-layer-initialization-raw-runtime-trace/v1',
           'rows': rows, 'rows_observed': 16, **module.FLAGS}
    module.validate_raw_trace(raw, {'rows': rows})
    broken = copy.deepcopy(raw)
    broken['rows'] = rows[-1:]
    with pytest.raises(ValueError, match='raw forward trace'):
        module.validate_raw_trace(broken, {'rows': rows})
    with pytest.raises(ValueError, match='raw forward trace'):
        module.validate_raw_trace(raw, {'rows': list(reversed(rows))})
