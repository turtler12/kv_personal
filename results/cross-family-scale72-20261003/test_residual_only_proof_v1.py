"""Mutation checks for the residual-only checkpoint proof."""
import unittest

import torch

from verify_residual_only_v1 import compare


class ProofTests(unittest.TestCase):
    def setUp(self):
        self.initial = {name: torch.zeros(2, 1, 3)
                        for name in ('x_mean', 'x_scale', 'y_mean', 'y_scale', 'weight', 'bias', 'down', 'up')}
        self.initial['selected'] = torch.tensor([0, 1])
        self.current = {name: value.clone() for name, value in self.initial.items()}
        self.current['down'].add_(1)
        self.current['up'].add_(1)

    def test_initial_and_trained_residuals_pass(self):
        compare(self.initial, self.initial, step=0)
        self.assertEqual(compare(self.initial, self.current, step=128)['changed_residual_parameters'], ['down', 'up'])

    def test_affine_or_buffer_drift_fails(self):
        for name in ('weight', 'bias', 'x_mean', 'y_scale', 'selected'):
            with self.subTest(name=name):
                current = {key: value.clone() for key, value in self.current.items()}
                current[name].add_(1)
                with self.assertRaises(AssertionError):
                    compare(self.initial, current, step=128)

    def test_missing_training_or_nonfinite_residual_fails(self):
        for name in ('down', 'up'):
            with self.subTest(name=name):
                current = {key: value.clone() for key, value in self.current.items()}
                current[name] = self.initial[name]
                with self.assertRaises(AssertionError):
                    compare(self.initial, current, step=128)
        self.current['up'][0, 0, 0] = float('nan')
        with self.assertRaises(AssertionError):
            compare(self.initial, self.current, step=128)


if __name__ == '__main__':
    unittest.main()
