"""Mutation tests for the independent V9 rank-only lineage validator."""

import copy
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('validate_results_v9', HERE / 'validate_results_v9.py')
assert SPEC is not None and SPEC.loader is not None
VALIDATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VALIDATOR)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


class Rank128IterationValidationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / 'campaign-v9'
        self.root.mkdir()
        evidence = VALIDATOR.EVIDENCE
        parent = evidence / 'campaign-v7'
        old = VALIDATOR.contract.read(parent / 'config.json')
        config = copy.deepcopy(old)
        config['rank'] = 128
        config['excluded_identities']['path'] = (
            '/home/ubuntu/cross-family-scale72-20261003/src-v8/historical-excluded-identities.json'
        )
        write(self.root / 'config.json', config)
        (self.root / 'data').mkdir()
        for name in ('hashes.json', 'train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json'):
            shutil.copyfile(parent / 'data' / name, self.root / 'data' / name)
        parent_audit_path = evidence / 'independent-development-validation-v7.json'
        parent_audit = VALIDATOR.contract.read(parent_audit_path)
        repair = {
            'schema_version': 'scale72-rank128-runtime-repair/v1',
            'predecessor_source_version': 'src-v7',
            'predecessor_campaign': 'campaign-v8',
            **{field: VALIDATOR.contract.sha(evidence / name) for field, name in {
                'failed_prepare_launch_sha256': 'prepare-v8-launch.json',
                'failed_prepare_supervisor_sha256': 'prepare-v8-supervisor.json',
                'failed_prepare_exit_sha256': 'prepare-v8-exit.json',
                'failed_prepare_log_sha256': 'prepare-v8.log',
            }.items()},
            'failed_stage': 'prepare', 'failed_exit_code': 1, 'gpu_used': False,
            'predecessor_output_absent': True,
            'repair': 'stage the omitted parent tokenizer-audit evidence; scientific protocol unchanged',
        }
        prepared = {
            'runtime_repair': repair,
            'config_sha256': VALIDATOR.contract.sha(self.root / 'config.json'),
            'data_hash_manifest_sha256': VALIDATOR.contract.sha(self.root / 'data/hashes.json'),
            'parent_config_sha256': VALIDATOR.contract.sha(parent / 'config.json'),
            'parent_independent_audit_sha256': VALIDATOR.contract.sha(parent_audit_path),
            'old_rank': 64,
            'new_rank': 128,
            'gpu_used': False,
        }
        write(self.root / 'prepare/DONE.json', prepared)
        parent_iteration = VALIDATOR.contract.read(parent / 'iteration.json')
        data_hashes = VALIDATOR.contract.read(parent / 'data/hashes.json')
        precision_paths = {
            'independent_audit': evidence / 'precision-diagnostic-v2-independent-validation-v1.json',
            'result': evidence / 'precision-diagnostic-v2/result.json',
            'done': evidence / 'precision-diagnostic-v2/DONE.json',
            'rows': evidence / 'precision-diagnostic-v2/rows.jsonl',
            'exit': evidence / 'precision-diagnostic-v2-exit.json',
            'supervisor': evidence / 'precision-diagnostic-v2-supervisor.json',
            'token_audit': evidence / 'precision-diagnostic-v2-token-audit-v1.json',
        }
        iteration = {
            'runtime_repair': repair,
            'schema_version': 'scale72-rank128/v1',
            'parent_campaign': 'campaign-v7',
            'parent_config_sha256': VALIDATOR.contract.sha(parent / 'config.json'),
            'parent_verdict_sha256': VALIDATOR.contract.sha(parent / 'development/REJECTED.json'),
            'parent_supervisor_sha256': VALIDATOR.contract.sha(evidence / 'campaign-v7-supervisor.json'),
            'parent_independent_audit_sha256': VALIDATOR.contract.sha(parent_audit_path),
            'parent_validator_sha256': parent_audit['artifact_sha256']['validator'],
            'parent_development_artifact_sha256': parent_audit['artifact_sha256'],
            'parent_selection_artifact_sha256': parent_audit['selection_artifact_sha256'],
            'parent_data_hashes': data_hashes,
            'new_config_sha256': VALIDATOR.contract.sha(self.root / 'config.json'),
            'new_prepare_done_sha256': VALIDATOR.contract.sha(self.root / 'prepare/DONE.json'),
            'new_data_hashes': data_hashes,
            'changed_source_modules': [],
            'source_code_sha256_unchanged': True,
            'old_rank': 64,
            'new_rank': 128,
            'lr_unchanged': 7.5e-6,
            'parent_precision_diagnostic_sha256': {
                name: VALIDATOR.contract.sha(path) for name, path in precision_paths.items()
            },
            'parent_precision_diagnostic_non_rescue': True,
            'parent_prefill_source_sha256': parent_iteration['parent_prefill_source_sha256'],
            'ridge_fit_policy': old['ridge_fit_policy'],
            'scientific_change': 'residual rank 64 to 128; all other protocol fields unchanged',
            'training_initialization': 'fresh ridge fit, captures, and AdamW; no inherited stages or checkpoints',
            'evaluation_data_byte_identical': ['train.json', 'dev.json', 'test.json', 'warmup.json', 'final.json'],
            'inherited_stages': [],
            'new_stages': ['smoke', 'train', 'development', 'final'],
            'final_has_not_run': True,
        }
        for field in ('parent_ridge_diagnostic_independent_audit_sha256',
                      'parent_ridge_diagnostic_result_sha256',
                      'parent_ridge_diagnostic_done_sha256',
                      'parent_ridge_diagnostic_supervisor_sha256',
                      'parent_ridge_diagnostic_exit_sha256'):
            iteration[field] = parent_iteration[field]
        write(self.root / 'iteration.json', iteration)

    def tearDown(self):
        self.temp.cleanup()

    def validate(self):
        config = VALIDATOR.contract.read(self.root / 'config.json')
        return VALIDATOR._require_rank128_iteration(self.root, config)

    def mutate_json(self, relative, mutate):
        path = self.root / relative
        value = VALIDATOR.contract.read(path)
        mutate(value)
        write(path, value)

    def test_accepts_rank_only_fixture(self):
        self.assertEqual(self.validate()['new_rank'], 128)

    def test_rejects_protocol_mutations(self):
        mutations = (
            ('iteration.json', lambda value: value.pop('runtime_repair')),
            ('iteration.json', lambda value: value['runtime_repair'].__setitem__('gpu_used', True)),
            ('iteration.json', lambda value: value['runtime_repair'].__setitem__(
                'failed_prepare_log_sha256', '0' * 64)),
            ('prepare/DONE.json', lambda value: value.pop('runtime_repair')),
            ('config.json', lambda value: value.__setitem__('lr', 1e-5)),
            ('config.json', lambda value: value.__setitem__('rank', 96)),
            ('config.json', lambda value: value['source_code_sha256'].__setitem__(
                next(iter(value['source_code_sha256'])), '0' * 64)),
            ('iteration.json', lambda value: value.pop('parent_precision_diagnostic_sha256')),
        )
        for relative, mutate in mutations:
            with self.subTest(relative=relative, mutate=mutate):
                original = (self.root / relative).read_bytes()
                try:
                    self.mutate_json(relative, mutate)
                    with self.assertRaises(ValueError):
                        self.validate()
                finally:
                    (self.root / relative).write_bytes(original)

    def test_rejects_changed_data(self):
        path = self.root / 'data/dev.json'
        path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaises(ValueError):
            self.validate()

    def test_rejects_parent_audit_semantic_mutation(self):
        audit_path = VALIDATOR.EVIDENCE / 'independent-development-validation-v7.json'
        original_read = VALIDATOR.contract.read

        def altered_read(path):
            value = original_read(path)
            if Path(path) == audit_path:
                value = copy.deepcopy(value)
                value['protocol_valid'] = False
            return value

        VALIDATOR.contract.read = altered_read
        try:
            with self.assertRaises(ValueError):
                self.validate()
        finally:
            VALIDATOR.contract.read = original_read


if __name__ == '__main__':
    unittest.main()
