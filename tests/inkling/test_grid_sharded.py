import pytest
import torch

from kvt_vllm.inkling_grid_memory import apply_weights
from kvt_vllm.inkling_grid_sharded import patch_bank, project_source, project_source_cpu_streamed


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


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="requires an exclusive eight-GPU gate")
@pytest.mark.parametrize("tokens", [1, 513, 1025])
def test_pinned_cpu_projection_exact_on_eight_cuda_sources(tokens):
    from kvt_vllm.inkling_grid_reference import project_columns

    torch.manual_seed(19)
    columns = [torch.randn(tokens, 128).bfloat16() for _ in range(16)]
    columns.append(torch.randn(tokens, 4608).bfloat16())
    cuda_columns = [column.to(f"cuda:{i % 8 if i < 16 else 0}") for i, column in enumerate(columns)]

    class Source:
        def ready(self, role, rank=0):
            assert role in {"source", "embeddings"}

        def tensor(self, name):
            if name == "embeddings":
                return cuda_columns[-1]
            _, rank, visit, state = name.split("/")
            assert visit == "5"
            return cuda_columns[int(rank) + 8 * (state == "cached_v")]

    weight = torch.randn(6656, 64).bfloat16()
    assert torch.equal(project_source_cpu_streamed(Source(), weight), project_columns(columns, weight))
