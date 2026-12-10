import torch

from kvt_vllm.inkling_grid_lexical import gather_globals, lexical_rows
from scripts.inkling_dev_grid_lexical import local_vocabulary


def test_lookup_uses_the_true_previous_token_across_chunks_and_native_grid_flags():
    ids = torch.tensor([2, 4, 2, 3, 4, 3])
    vocab = torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0], [5.0, 5.0]], dtype=torch.bfloat16)
    e = vocab[ids]
    prev = torch.cat([torch.zeros(1, 2, dtype=e.dtype), e[:-1]])
    li, words = local_vocabulary(ids, torch.stack([e, prev], 1))
    w = dict(word=torch.cat([torch.ones(2, 16384), torch.full((2, 16384), 2.0)]).bfloat16())
    cur, old = lexical_rows(words, w)
    pos = torch.tensor([0, 2, 5])
    coarse = torch.zeros(3, 2, 8, 2048, dtype=torch.bfloat16)
    coarse[:, 1] = 10
    got = gather_globals(li, cur, old, pos, coarse, torch.zeros(16384), 2, 6)
    expected = e[2:].float().sum(1) + 2 * prev[2:].float().sum(1) + torch.tensor([10, 0, 0, 10])
    assert torch.equal(got[:, 0, 0].float(), expected)
