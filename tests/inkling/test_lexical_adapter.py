import torch
from test_vllm_map import arguments
from test_vllm_map import trained as trained

from kvt_vllm import inkling_map
from scripts.inkling_lexical_adapter import gather_features


def test_lexical_history_uses_only_existing_causal_tokens():
    table = torch.tensor([[1, 2, 9], [3, 4, 8], [5, 6, 7]])
    ids = torch.tensor([1, 0, 2])
    expected = torch.tensor([[3, 4, 0, 0, 0], [1, 2, 8, 0, 0], [5, 6, 9, 8, 0]]).float()
    torch.testing.assert_close(gather_features(table, ids, torch.arange(3), 2), expected)
    torch.testing.assert_close(gather_features(table, ids, torch.tensor([2]), 2), expected[2:])


def test_overlay_changes_only_mapped_tokens_and_records_identity(trained):
    class ExampleAdapter:
        adapter_sha256 = "2" * 64
        format = "test"

        def predict(self, key, features, baseline):
            return baseline + 2 if key == "0.cached_k" else baseline

    directory, sources, kwargs = arguments(trained, length=7, head=4)
    expected, before = inkling_map.translate(directory, sources, **kwargs)
    actual, after = inkling_map.translate(directory, sources, adapter=ExampleAdapter(), **kwargs)
    assert before["mapper_sha256"] == after["baseline_sha256"] != after["mapper_sha256"]
    assert after["adapter_sha256"] == ExampleAdapter.adapter_sha256
    for e, a in zip(expected, actual, strict=True):
        for index, (old, new) in enumerate(zip(e["snapshot"]["states"], a["snapshot"]["states"], strict=True)):
            for kind, tensor in old["groups"].items():
                if index == 0 and kind == "cached_k":
                    cut = max(0, 4 - old["kv_start"])
                    torch.testing.assert_close(tensor[:cut], new["groups"][kind][:cut])
                    assert not torch.equal(tensor[cut:], new["groups"][kind][cut:])
                else:
                    torch.testing.assert_close(tensor, new["groups"][kind])
