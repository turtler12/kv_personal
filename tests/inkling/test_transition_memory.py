import torch

from kvt_vllm.inkling_transition_memory import VOCAB, lookup, project, restore, table, transition, tweak


def test_bigram_is_ordered_and_resets_per_document():
    x = torch.tensor([3, 8, 3])
    assert transition(x).tolist() == [VOCAB * VOCAB + 3, 3 * VOCAB + 8, 8 * VOCAB + 3]


def test_shrunk_table_falls_back_on_unseen_or_rare_keys():
    ix = torch.tensor([4, 4, 7])
    target = torch.tensor([[2.0], [4.0], [16.0]])
    keys = torch.tensor([1, 4, 7, 9])
    assert lookup(keys, table(ix, target, shrink=2, min_count=2)).flatten().tolist() == [0, 1.5, 0, 0]
    assert lookup(keys, table(ix, target, shrink=2, min_count=4)).abs().sum() == 0


def test_project_restore_use_each_state_basis_and_kv_gains_independently():
    basis = torch.zeros(16, 1024, 2)
    basis[:, 0, 0] = 1
    basis[:, 1, 1] = 1
    residual = torch.arange(2 * 16 * 1024).reshape(2, 16, 1024).float()
    recon = restore(project(residual.flatten(1), basis), basis)
    assert torch.equal(recon.reshape_as(residual)[:, :, :2], residual[:, :, :2])
    assert not recon.reshape_as(residual)[:, :, 2:].count_nonzero()
    changed = tweak(torch.zeros_like(recon), recon, torch.tensor([0, 1])).reshape_as(residual)
    assert not changed[:, ::2].count_nonzero()
    assert torch.equal(changed[:, 1::2], recon.bfloat16().reshape_as(residual)[:, 1::2])
