import torch

from kvt_vllm.inkling_retrieval_run import cpu_snapshot


def test_snapshot_copies_only_slices_and_does_not_alias_live_cache():
    storage = torch.arange(1000, dtype=torch.bfloat16)
    record = {"states": [{"groups": {"k": storage[12:24].view(3, 4)}}], "identity": ("native", 8)}
    saved = cpu_snapshot(record)
    tensor = saved["states"][0]["groups"]["k"]
    assert tensor.untyped_storage().nbytes() == 12 * 2
    assert saved["identity"] == ("native", 8)
    expected = tensor.clone()
    storage.zero_()
    assert torch.equal(tensor, expected)
