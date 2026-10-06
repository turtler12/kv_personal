from __future__ import annotations

import copy
import fcntl
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import train_expanded_facts_v1 as trainer  # noqa: E402


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def prepared(tmp_path):
    output = tmp_path / trainer.CANDIDATE
    policy = tmp_path / trainer.SOURCE / 'policy.json'
    schedule = [{'update': i + 1, 'base_id': f'private-base-{i}',
                 'assigned_length': trainer.LENGTHS[i % 4]} for i in range(512)]
    augmentation = [{'update': i + 1, 'target_tokens': [item['assigned_length']] * 4}
                    for i, item in enumerate(schedule)]
    # Two maximum-length ties must select the first in frozen update order.
    augmentation[7]['target_tokens'][3] += 1
    augmentation[11]['target_tokens'][2] += 1
    negatives = [{'context_index': i} for i in range(2048)]
    config = dict(schema_version=trainer.SCHEMA, candidate=trainer.CANDIDATE, updates=512,
                  checkpoint_steps=list(trainer.CHECKPOINT_STEPS), rank=64, seed=202610041,
                  record_order_augmentation_audit_sha256='c' * 64,
                  hardest_color_negative_audit_sha256='d' * 64)
    for name, key, value in (
        ('schedule.json', 'schedule_sha256', schedule),
        ('record-order-augmentations.json', 'record_order_augmentations_sha256', augmentation),
        ('hardest-color-negatives.json', 'hardest_color_negatives_sha256', negatives),
    ):
        write(output / 'prepare' / name, value)
        config[key] = trainer.sha(output / 'prepare' / name)
    write(output / 'config.json', config)
    write(output / 'prepare/independent-audit.json', {'validation_passed': True})
    write(policy, {})
    write(tmp_path / trainer.SOURCE / 'deployment-manifest.json', {})
    write(tmp_path / 'campaign-v13/development/selection.json', {'checkpoint_sha256': trainer.PARENT_CHECKPOINT_SHA256})
    return NS(root=tmp_path, output=output, policy=policy, config=config, schedule=schedule,
              augmentations=augmentation, negatives=negatives)


def test_full_prepared_product_and_largest_smoke_tie(prepared):
    assert trainer.verify_inputs(prepared.output, prepared.config) == (
        prepared.schedule, prepared.augmentations, prepared.negatives)
    assert trainer.choose_smoke(prepared.schedule, prepared.augmentations)['update'] == 8


@pytest.mark.parametrize('field,value', [('updates', 128), ('rank', 128), ('seed', 202610062),
                                      ('checkpoint_steps', [0, 32, 64, 96, 128]), ('candidate', 'other')])
def test_configuration_drift_refused(prepared, field, value):
    with pytest.raises(ValueError, match='configuration'):
        trainer.verify_inputs(prepared.output, {**prepared.config, field: value})


@pytest.mark.parametrize('change', ['missing_update', 'duplicate_base', 'bad_length', 'bool_update', 'order'])
def test_schedule_coverage_refused_even_with_refreshed_hash(prepared, change):
    schedule = copy.deepcopy(prepared.schedule)
    if change == 'missing_update':
        schedule.pop()
    elif change == 'duplicate_base':
        schedule[1]['base_id'] = schedule[0]['base_id']
    elif change == 'bad_length':
        schedule[0]['assigned_length'] = 8192
    elif change == 'bool_update':
        schedule[0]['update'] = True
    else:
        schedule[0], schedule[1] = schedule[1], schedule[0]
    path = prepared.output / 'prepare/schedule.json'
    write(path, schedule)
    with pytest.raises(ValueError, match='512-base'):
        trainer.verify_inputs(prepared.output, {**prepared.config, 'schedule_sha256': trainer.sha(path)})


def test_altered_bytes_refused_before_parsing(prepared):
    (prepared.output / 'prepare/schedule.json').write_text('not json')
    with pytest.raises(ValueError, match='bytes differ'):
        trainer.verify_inputs(prepared.output, prepared.config)


@pytest.mark.parametrize('bad', ['nonfinite_before', 'nonfinite_after', 'frozen_before', 'frozen_after', 'unchanged'])
def test_state_gate_rejects_drift(bad):
    before = dict(all_floating_state_finite=True, frozen_state_bit_identical=True, trainable_state_sha256='a')
    after = {**before, 'trainable_state_sha256': 'b'}
    if bad == 'unchanged':
        after['trainable_state_sha256'] = 'a'
    else:
        part, when = bad.split('_')
        (before if when == 'before' else after)[
            'all_floating_state_finite' if part == 'nonfinite' else 'frozen_state_bit_identical'] = False
    with pytest.raises(RuntimeError, match='invariant'):
        trainer.verify_state(before, after, require_update=True)


@pytest.fixture
def fake_execution(monkeypatch, prepared):
    seen = NS(loads=[], updates=[], negatives=[], checkpoints=[], optimizer=[], resets=[])
    class Mapper:
        step = 0
        def state_dict(self):
            return {**{key: key for key in trainer.FROZEN_FIELDS}, 'down': self.step, 'up': self.step}
    model = NS(parameters=lambda: [NS(requires_grad=False)], config=NS(to_dict=lambda: {}))
    def load_runtime(args, checkpoint):
        assert checkpoint == 'fresh-parent'
        runtime = NS(mapper=Mapper(), source=model, target=model)
        seen.loads.append(runtime)
        return runtime
    def contexts(runtime, item, scale, augmentation):
        assert augmentation == prepared.augmentations[item['update'] - 1]
        return [dict(source_tokens=item['assigned_length'], target_prefix_tokens=item['assigned_length']) for _ in range(4)]
    def check_negatives(runtime, item, contexts, scale, negatives):
        start = (item['update'] - 1) * 4
        assert negatives == prepared.negatives[start:start + 4] and len(contexts) == 4
        seen.negatives.append(item['update'])
    def update(runtime, contexts, optimizer, mse, **kwargs):
        assert mse == .05 and kwargs['margin_weight'] == .1 and kwargs['margin'] == 1.0
        assert len(contexts) == 4 and kwargs['capture_training_case'] == 'frozen-capture'
        runtime.mapper.step += 1
        seen.updates.append(runtime.mapper.step)
        return {'loss': 1.0}
    def checkpoint(path, mapper, step, config):
        seen.checkpoints.append(step)
        write(path, {'step': step, 'state': mapper.step})
    def append(path, value):
        with path.open('a') as stream:
            stream.write(json.dumps(value) + '\n')
    def identity(item, contexts):
        return {'base_id_sha256': hashlib.sha256(item['base_id'].encode()).hexdigest()}
    scale = NS(_load_runtime=load_runtime, _mapper_optimizer_parameters=lambda mapper, mode: [mapper],
               _assert_mapper_training_gradients=lambda mapper, mode: None,
               _capture_training_case='frozen-capture', _runtime_placement=lambda runtime: {'verified': True},
               _mapper_training_policy_record=lambda *args, **kwargs: {'mode': 'residual-only'})
    legacy = NS(PARENT_CHECKPOINT_SHA256=trainer.PARENT_CHECKPOINT_SHA256,
                OPTIMIZER_POLICY=dict(name='AdamW', lr=3.75e-6, eps=1e-6, weight_decay=.001, foreach=False),
                production=lambda root: (scale, None, None), objective_module=lambda: NS(train_update=update),
                _configure_gpu_numerics=lambda torch, seed: {'seed': seed},
                _checkpoint=lambda root, selection: 'fresh-parent', _args=lambda config: {},
                _tensor_hash=lambda value: str(value), _runtime_contexts=contexts,
                _runtime_negative_records=check_negatives, _finite_metrics=lambda metrics: None,
                _training_identity_hashes=identity, hash_json=lambda value: hashlib.sha256(json.dumps(value).encode()).hexdigest(),
                _cuda_peaks=lambda torch: {str(i): dict(allocated_bytes=10, reserved_bytes=20) for i in range(4)},
                _state_report=lambda mapper, frozen: dict(all_floating_state_finite=True,
                    frozen_state_bit_identical=True, trainable_state_sha256={'down': str(mapper.step), 'up': str(mapper.step)}),
                _save_checkpoint=checkpoint, append_event=append)
    def adam(parameters, **kwargs):
        seen.optimizer.append(kwargs)
        return 'fresh-optimizer'
    torch = NS(optim=NS(AdamW=adam), cuda=NS(reset_peak_memory_stats=seen.resets.append, empty_cache=lambda: None))
    preparer = NS(load_prepared=lambda *args: (prepared.config, {'validation_passed': True}),
                  load_legacy=lambda root: legacy, production=lambda *args: (scale, None, None, None))
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setattr(trainer, 'require_gpu_host_lock', lambda *args: None)
    monkeypatch.setattr(trainer, 'load_preparer', lambda *args: preparer)
    return NS(seen=seen, legacy=legacy, preparer=preparer, model=model)


def test_smoke_then_512_updates_reload_parent_exact_cadence_and_no_private_ids(prepared, fake_execution):
    for phase in ('smoke', 'train'):
        trainer.execute(phase, prepared.root, prepared.output, prepared.policy)
    seen = fake_execution.seen
    assert len(seen.loads) == 2 and seen.loads[0] is not seen.loads[1]
    assert seen.updates == [1, *range(1, 513)]
    assert seen.negatives == [8, *range(1, 513)]
    assert seen.checkpoints == [0, 128, 256, 384, 512]
    assert len(seen.optimizer) == 2 and seen.optimizer[0] == seen.optimizer[1] == dict(
        lr=3.75e-6, eps=1e-6, weight_decay=.001, foreach=False)
    events = (prepared.output / 'train/events.jsonl').read_text()
    assert len(events.splitlines()) == 512 and 'private-base' not in events
    done = trainer.read(prepared.output / 'train/DONE.json')
    assert done['total_contexts'] == 2048 and done['total_questions'] == 16384
    assert done['total_supervised_tokens'] == 32768 and not done['development_or_final_evaluated']
    assert len(done['checkpoint_sha256']) == 5
    assert trainer.read(prepared.output / 'smoke/result.json')['selected_update'] == 8
    with pytest.raises(FileExistsError):
        trainer.execute('train', prepared.root, prepared.output, prepared.policy)
    assert len(seen.loads) == 2


def test_missing_independent_audit_stops_before_model_load(prepared, fake_execution):
    def refuse(*args):
        raise ValueError('audit required')
    fake_execution.preparer.load_prepared = refuse
    with pytest.raises(ValueError, match='audit required'):
        trainer.execute('smoke', prepared.root, prepared.output, prepared.policy)
    assert not fake_execution.seen.loads and not (prepared.output / 'smoke').exists()


def test_bad_optimizer_stops_before_gpu(prepared, fake_execution):
    fake_execution.legacy.OPTIMIZER_POLICY['lr'] = .01
    with pytest.raises(ValueError, match='optimizer'):
        trainer.execute('smoke', prepared.root, prepared.output, prepared.policy)
    assert not fake_execution.seen.loads


def test_contradictory_smoke_failure_refuses_training(prepared, fake_execution):
    trainer.execute('smoke', prepared.root, prepared.output, prepared.policy)
    write(prepared.output / 'smoke/FAILED.json', {'error_type': 'RuntimeError'})
    with pytest.raises(ValueError, match='failure marker'):
        trainer.execute('train', prepared.root, prepared.output, prepared.policy)
    assert len(fake_execution.seen.loads) == 1 and not (prepared.output / 'train').exists()


def test_production_source_verification_runs_before_model_load(prepared, fake_execution):
    def refuse(*args):
        raise ValueError('production source differs')
    fake_execution.preparer.production = refuse
    with pytest.raises(ValueError, match='production source differs'):
        trainer.execute('smoke', prepared.root, prepared.output, prepared.policy)
    assert not fake_execution.seen.loads and not (prepared.output / 'smoke').exists()


def test_unfrozen_model_records_failure_without_update(prepared, fake_execution):
    fake_execution.model.parameters = lambda: [NS(requires_grad=True)]
    with pytest.raises(RuntimeError, match='remain frozen'):
        trainer.execute('smoke', prepared.root, prepared.output, prepared.policy)
    assert not fake_execution.seen.updates
    assert trainer.read(prepared.output / 'smoke/FAILED.json')['error_type'] == 'RuntimeError'
    assert not (prepared.output / 'smoke/DONE.json').exists()


def test_lock_requires_original_gpu_environment_and_held_descriptor(monkeypatch, prepared):
    monkeypatch.setattr(trainer, 'ROOT', prepared.root)
    monkeypatch.setattr(trainer, 'MACHINE_SHA256', trainer.sha(Path('/etc/hosts')))
    original_sha = trainer.sha
    monkeypatch.setattr(trainer, 'sha', lambda path: original_sha(Path('/etc/hosts'))
                        if path == Path('/etc/machine-id') else original_sha(path))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1,2,3')
    lock = prepared.root / 'h100-campaign.lock'
    with lock.open('a+') as stream:
        monkeypatch.setenv('EXPANDED_FACTS_LOCK_FD', str(stream.fileno()))
        with pytest.raises(RuntimeError, match='not held'):
            trainer.require_gpu_host_lock(prepared.root, prepared.output, prepared.policy)
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        trainer.require_gpu_host_lock(prepared.root, prepared.output, prepared.policy)
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '4,5,6,7')
        with pytest.raises(RuntimeError, match='original host'):
            trainer.require_gpu_host_lock(prepared.root, prepared.output, prepared.policy)
