import torch

from kvt_vllm.inkling_tail_queries import compact_bias


def test_compact_kernel_bias_preserves_heads_causality_and_extent():
    rows = torch.arange(2 * 3 * 512).reshape(2, 3, 512).float()
    positions = torch.tensor([300, 400])
    origins = torch.tensor([-83, 17])
    keys = torch.tensor([0, 50, 200, 299, 300, 399, 400, 401])
    actual = compact_bias(rows, origins, positions, keys)
    for q in range(2):
        for h in range(3):
            for j, key in enumerate(keys):
                distance = positions[q] - key
                expected = -torch.inf if distance < 0 else 0 if distance >= 256 else rows[q, h, key - origins[q]]
                assert actual[q, h, j] == expected
