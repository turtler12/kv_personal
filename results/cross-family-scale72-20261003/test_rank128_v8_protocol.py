"""Focused mutation tests for the V8 one-factor and step-zero gates."""

import copy
import importlib.util
from pathlib import Path
import unittest


HERE = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location('supervise_v8', HERE / 'supervise_v8.py')
assert SPEC is not None
SUPERVISOR = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(SUPERVISOR)


class Rank128ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.source = Path('/frozen/src-v7')
        self.old = {
            'rank': 64,
            'lr': 7.5e-6,
            'seed': 72,
            'source_code_sha256': {'driver.py': 'a' * 64},
            'ridge_fit_policy': {'accumulation': 'fp64'},
            'training_context_policy': {'paired': True},
            'excluded_identities': {'path': '/frozen/src-v6/excluded.json', 'sha256': 'b' * 64},
        }
        self.new = copy.deepcopy(self.old)
        self.new['rank'] = 128
        self.new['excluded_identities']['path'] = str(self.source / 'excluded.json')

    def test_only_rank_and_exclusion_path_may_change(self):
        self.assertTrue(SUPERVISOR.require_rank_only_config(self.old, self.new, self.source))
        for key, value in [('lr', 1e-5), ('seed', 73)]:
            changed = copy.deepcopy(self.new)
            changed[key] = value
            with self.assertRaises(RuntimeError):
                SUPERVISOR.require_rank_only_config(self.old, changed, self.source)

    def test_rank_step0_proof_rejects_mutations(self):
        proof = {
            'schema_version': 'scale72-rank128-step0-equivalence/v1',
            'validation_passed': True,
            'old_rank': 64,
            'new_rank': 128,
            'static_and_affine_bit_identical': True,
            'both_up_zero': True,
            'prediction_bit_identical': True,
            'cpu_only': True,
            'checkpoint_sha256': {
                'campaign-v7': 'a' * 64,
                'campaign-v8': 'b' * 64,
            },
            'config_sha256': {
                'campaign-v7': 'c' * 64,
                'campaign-v8': 'd' * 64,
            },
        }
        self.assertTrue(SUPERVISOR.require_rank_step0_result(proof))
        for key in ('validation_passed', 'both_up_zero', 'prediction_bit_identical'):
            changed = copy.deepcopy(proof)
            changed[key] = False
            with self.assertRaises(RuntimeError):
                SUPERVISOR.require_rank_step0_result(changed)
        changed = copy.deepcopy(proof)
        del changed['checkpoint_sha256']['campaign-v8']
        with self.assertRaises(RuntimeError):
            SUPERVISOR.require_rank_step0_result(changed)


if __name__ == '__main__':
    unittest.main()
