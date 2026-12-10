import pytest
import torch

from scripts.inkling_small_aux_fit import features, split_docs


def test_aux_features_never_use_later_native_banks():
    x = torch.arange(2 * 8704).reshape(2, 8704)
    y = torch.arange(2 * 16 * 1024).reshape(2, 16, 1024)
    result = features(x, y)
    changed = y.clone()
    changed[:, 2:] = -999
    assert result.shape == (2, 6656)
    assert torch.equal(result, features(x, changed))
    assert torch.equal(result[:, :1024], y[:, 0])
    assert torch.equal(result[:, 1024:2048], y[:, 1])
    assert torch.equal(result[:, 2048:], x[:, -4608:])


def test_aux_split_excludes_dev_and_calibration_from_fit():
    docs = [
        dict(id=f"inkling-retrieval-fit/{kind}/{i}", text_sha256=f"{kind}-{i}")
        for kind in ("binding", "revision", "two_hop")
        for i in range(16)
    ]
    fit, calibration = split_docs(docs)
    assert len(fit) == 36 and len(calibration) == 12
    assert not {d["id"] for d in fit} & {d["id"] for d in calibration}
    docs[0]["id"] = "inkling-retrieval-dev/binding/0"
    with pytest.raises(AssertionError):
        split_docs(docs)


def test_two_native_banks_exclude_later_teacher_rows():
    x = torch.randn(3, 8704)
    y = torch.randn(3, 16, 1024)
    actual = features(x, y, 11)
    changed = y.clone()
    changed[:, 4:] = float("nan")
    assert actual.shape == (3, 8704)
    assert torch.equal(actual, features(x, changed, 11))
    assert torch.equal(actual[:, :4096], y[:, :4].flatten(1))


def test_three_native_banks_exclude_later_teacher_rows():
    x, y = torch.randn(2, 8704), torch.randn(2, 16, 1024)
    actual = features(x, y, 17)
    changed = y.clone()
    changed[:, 6:] = float("nan")
    assert actual.shape == (2, 10752)
    assert torch.equal(actual, features(x, changed, 17))
