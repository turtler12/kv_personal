import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "norm_select_cases", Path(__file__).with_name("select_cases.py")
)
assert spec and spec.loader
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def fixtures():
    cases = [
        {
            "id": str(i),
            "article_sha256": f"article-{i}",
            "prefix_bucket": m.BUCKETS[i % 2],
        }
        for i in range(960)
    ]
    data = {
        "training_cases": list(reversed(cases)),
        "training_order": [
            {"case_id": str(i), "step": i + 1, "epoch": 1} for i in range(960)
        ],
    }
    sources = {
        "records": [
            {
                "case_id": c["id"],
                "article_sha256": c["article_sha256"],
                "file": {"path": "/source/" + c["id"]},
                "stat_identity": {"path": "/source/" + c["id"]},
            }
            for c in cases
        ]
    }
    return data, sources


def test_accepted_order_not_case_storage_order():
    data, sources = fixtures()
    result = m.select(data, sources)
    assert result["calibration"]["case_ids"] == [str(i) for i in range(32)]
    assert result["measurement"]["case_ids"] == [str(i) for i in range(32, 64)]
    assert result["measurement"]["original_steps"] == list(range(33, 65))
    assert result["tensor_values_read"] is False


@pytest.mark.parametrize(
    "change",
    ["duplicate_id", "overlap_article", "wrong_source", "wrong_step", "unknown_bucket"],
)
def test_bad_metadata_rejected(change):
    data, sources = fixtures()
    if change == "duplicate_id":
        data["training_order"][1]["case_id"] = "0"
    elif change == "overlap_article":
        data["training_cases"][-34]["article_sha256"] = "article-0"
        sources["records"][33]["article_sha256"] = "article-0"
    elif change == "wrong_source":
        sources["records"][0]["stat_identity"]["path"] = "/other"
    elif change == "wrong_step":
        data["training_order"][0]["step"] = 2
    else:
        data["training_cases"][0]["prefix_bucket"] = "unknown"
    with pytest.raises(ValueError):
        m.select(data, sources)


def test_bound_metadata_reader(tmp_path):
    path = tmp_path / "metadata.json"
    path.write_bytes(b"{}")
    expected = m.hashlib.sha256(b"{}").hexdigest()
    assert m.read_bound(path, expected) == b"{}"
    with pytest.raises(ValueError):
        m.read_bound(path, "0" * 64)
    link = tmp_path / "link.json"
    link.symlink_to(path)
    with pytest.raises(OSError):
        m.read_bound(link, expected)
