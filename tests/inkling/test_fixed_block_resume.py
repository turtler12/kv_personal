import pytest

from kvt_vllm.inkling_transfer import rank_paths
from scripts.inkling_fixed_block_resume import available


def test_partial_rank_cannot_be_reused_or_overwritten(tmp_path):
    ident = {"world": 2}
    name, receipt = available(tmp_path, "frozen", ident, [1, 3])
    assert (name, receipt) == ("frozen", None)
    rank_paths(tmp_path, name, 0)[0].write_bytes(b"partial")
    name, _ = available(tmp_path, "frozen", ident, [1, 3])
    assert name == "frozen-attempt1"
    rank_paths(tmp_path, name, 1)[1].write_bytes(b"partial")
    assert available(tmp_path, "frozen", ident, [1, 3])[0] == "frozen-attempt2"


def test_full_files_must_validate_all_receipts(tmp_path, monkeypatch):
    for rank in range(2):
        for p in rank_paths(tmp_path, "frozen", rank):
            p.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        available(tmp_path, "frozen", {"world": 2}, [1, 3])
    checks = []

    def checked(root, name, identity, length, token_hash, world):
        checks.append((name, length, world))
        return [{"rank": rank} for rank in range(world)]

    monkeypatch.setattr("scripts.inkling_fixed_block_resume.verify_ranks", checked)
    assert available(tmp_path, "frozen", {"world": 2}, [1, 3]) == ("frozen", [{"rank": 0}, {"rank": 1}])
    assert checks == [("frozen", 2, 2)]
