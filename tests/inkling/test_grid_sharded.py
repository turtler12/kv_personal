import torch

from kvt_vllm.inkling_grid_memory import apply_weights
from kvt_vllm.inkling_grid_sharded import patch_bank, project_source


def test_patch_bank_reference_order_head_and_both_original_inputs():
    torch.manual_seed(7)
    kv = torch.randn(19, 2, 128).bfloat16()
    phi = torch.randn(19, 128)
    key, value = [torch.randn(385, 128) / 40 for _ in range(2)]
    expected = apply_weights(phi, kv, 12, key, value)
    k, v = kv[:, 0].clone(), kv[:, 1].clone()
    patch_bank(k, v, phi, 12, key, value)
    assert torch.equal(k, expected[:, 0]) and torch.equal(v, expected[:, 1])
    assert torch.equal(k[:12], kv[:12, 0]) and torch.equal(v[:12], kv[:12, 1])


def test_zero_key_and_empty_suffix_preserve_bytes():
    kv = torch.randn(12, 2, 128).bfloat16()
    phi = torch.randn(12, 128)
    zero = torch.zeros(385, 128)
    k, v = kv[:, 0].clone(), kv[:, 1].clone()
    patch_bank(k, v, phi, 12, zero, zero)
    assert torch.equal(torch.stack([k, v], 1), kv)


def test_streamed_projection_rank_order_and_single_row_final_chunk():
    from kvt_vllm.inkling_grid_reference import project_columns

    torch.manual_seed(11)
    columns = [torch.randn(513, 128).bfloat16() for _ in range(16)]
    columns.append(torch.randn(513, 4608).bfloat16())

    class Source:
        def __init__(self):
            self.seen = []

        def ready(self, role, rank):
            assert role == "source"
            self.seen.append(rank)

        def tensor(self, name):
            if name == "embeddings":
                return columns[-1]
            _, rank, visit, state = name.split("/")
            assert visit == "5"
            return columns[int(rank) + 8 * (state == "cached_v")]

    weight = torch.randn(6656, 64).bfloat16()
    source = Source()
    actual = project_source(source, weight, device="cpu")
    assert torch.equal(actual, project_columns(columns, weight))
    assert source.seen == list(range(8))
