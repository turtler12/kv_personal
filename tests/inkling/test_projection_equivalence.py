import copy

import pytest
import torch

from kvt_vllm.inkling_projection_equivalence import evidence, validate
from scripts.inkling_official_inventory import save, sha


def checkpoint(root, projection, other):
    root.mkdir()
    torch.save(dict(projection=projection, learned_value=torch.tensor(other)), root / "weights.pt")
    save(root / "index.json", dict(complete=True, weights_sha256=sha(root / "weights.pt")))
    return root / "index.json"


def test_exact_projection_allows_changed_learned_mapper_but_preserves_both_identities(tmp_path):
    p = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    a = checkpoint(tmp_path / "a", p, 1)
    b = checkpoint(tmp_path / "b", p.clone(), 2)
    receipt = evidence(a, b)
    assert receipt["exact_equal"] and receipt["source_index_sha256"] != receipt["target_index_sha256"]
    assert receipt["projection_shape"] == [3, 4] and receipt["projection_dtype"] == "torch.bfloat16"
    assert validate(a, b, receipt) == receipt
    forged = copy.deepcopy(receipt)
    forged["projection_bytes_sha256"] = "wrong"
    with pytest.raises(ValueError, match="receipt differs"):
        validate(a, b, forged)


@pytest.mark.parametrize("change", ["value", "dtype", "shape"])
def test_projection_value_dtype_or_shape_change_is_not_equivalent(tmp_path, change):
    p = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    q = p.clone()
    if change == "value":
        q[0, 0] = 1
    if change == "dtype":
        q = q.float()
    if change == "shape":
        q = q.reshape(4, 3)
    a = checkpoint(tmp_path / "a", p, 1)
    b = checkpoint(tmp_path / "b", q, 2)
    with pytest.raises(ValueError, match="not byte-identical"):
        evidence(a, b)


def test_unpinned_changed_checkpoint_fails_before_projection_reuse(tmp_path):
    p = torch.ones(2, 2, dtype=torch.bfloat16)
    a = checkpoint(tmp_path / "a", p, 1)
    b = checkpoint(tmp_path / "b", p, 2)
    (a.parent / "weights.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint bytes changed"):
        evidence(a, b)
