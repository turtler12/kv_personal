"""pair_shuffle='cross_doc' (1015 null-map control): pairing, stage-1 row shuffle, stage-2 source prefix, config
hashing; 'none' leaves every existing config / path unchanged."""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from kvt.distill import DocObjective, pair_partner  # noqa: E402
from kvt.learn import shuffle_doc_rows  # noqa: E402


def test_pair_partner_is_a_derangement():
    for n in (2, 3, 7):
        p = pair_partner(n)
        assert sorted(p) == list(range(n)) and all(p[i] != i for i in range(n))
    with pytest.raises(ValueError):
        pair_partner(1)


def test_shuffle_doc_rows_moves_whole_documents():
    t = torch.arange(3 * 4).float().reshape(1, 1, 1, 12, 1)  # 3 docs x 4 rows
    out = shuffle_doc_rows(t, 3)[0, 0, 0, :, 0].tolist()
    assert out == [4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3]
    with pytest.raises(ValueError):
        shuffle_doc_rows(t, 5)


class _Stop(Exception):
    pass


def _fake_source(input_ids, **_kw):
    raise _Stop(input_ids)


def _objective(partner):
    obj = DocObjective.__new__(DocObjective)
    obj.torch, obj.src_partner, obj.doc_rows, obj.src_dev, obj.source_model = torch, partner, None, "cpu", _fake_source
    return obj


def test_source_prefix_comes_from_the_partner_doc():
    with pytest.raises(_Stop) as e:
        _objective(None)._source_layers([1, 2, 3], 0)
    assert e.value.args[0].tolist() == [[1, 2, 3]]  # aligned (default)
    with pytest.raises(_Stop) as e:
        _objective({0: [9, 8, 7, 6]})._source_layers([1, 2, 3], 0)
    assert e.value.args[0].tolist() == [[9, 8, 7]]  # partner's prefix, same length
    with pytest.raises(_Stop) as e:
        _objective({0: [9, 8, 7, 6], 1: [5, 5, 5, 5]})._source_layers_batch([[1, 2], [3, 4]], [0, 1])
    assert e.value.args[0].tolist() == [[9, 8], [5, 5]]


def test_config_hash_changes_only_when_set():
    from kvt.runconfig import RunConfig

    rec = Path(__file__).parent / "data" / "rc_a11b3dc31fd7.json"
    if not rec.exists():
        pytest.skip("reference record not available")
    d = json.loads(rec.read_text())
    rc = RunConfig.from_dict(d)
    assert rc.run_hash() == "a11b3dc31fd7"  # 'none' (absent) = the stored run, unchanged
    d2 = json.loads(rec.read_text())
    d2["learned"]["pair_shuffle"] = "cross_doc"
    for k in ("run_hash", "calib_key", "slug"):
        d2.pop(k, None)
    d2["store_tag"] = None  # a new config: canonical (collision-proof) tag
    rc2 = RunConfig.from_dict(d2)
    assert rc2.run_hash() != rc.run_hash() and rc2.calib_key() != rc.calib_key()
    assert "shuffle:cross-doc" in rc2.slug()
    assert rc2.stage_configs()[1].pair_shuffle == "cross_doc" and rc.stage_configs()[1].pair_shuffle == "none"
