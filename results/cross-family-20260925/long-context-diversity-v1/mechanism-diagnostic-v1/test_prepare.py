from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SPEC = importlib.util.spec_from_file_location("mechanism_prepare", HERE / "prepare.py")
assert SPEC and SPEC.loader
PREPARE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PREPARE
SPEC.loader.exec_module(PREPARE)

TRAIN = ROOT / "results/cross-family-20260925/long-context-diversity-v1/data-v1/train-cases.json"
DATA_MANIFEST = ROOT / "results/cross-family-20260925/long-context-diversity-v1/data-v1/manifest.json"
CAPTURES = ROOT / (
    "results/cross-family-20260925/long-context-diversity-v1/"
    "capture-mps-v1/capture/capture-manifest.json"
)
EXPECTED_IDS = [
    "train-20261005-054-t0090", "train-20261005-060-t0090",
    "train-20261005-037-t0090", "train-20261005-034-t0090",
    "train-20261005-017-t0090", "train-20261005-062-t0090",
    "train-20261005-032-t0256", "train-20261005-050-t0256",
    "train-20261005-030-t0256", "train-20261005-021-t0256",
    "train-20261005-043-t0256", "train-20261005-058-t0256",
    "train-20261005-019-t0512", "train-20261005-055-t0512",
    "train-20261005-047-t0512", "train-20261005-005-t0512",
    "train-20261005-027-t0512", "train-20261005-009-t0512",
    "train-20261005-015-t1024", "train-20261005-000-t1024",
    "train-20261005-004-t1024", "train-20261005-025-t1024",
    "train-20261005-008-t1024", "train-20261005-044-t1024",
]


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_exact_balanced_training_ids_from_frozen_cases() -> None:
    assert file_sha(TRAIN) == "cd6149c1ae5e7a49d255a60edb81f431de88b1523686ccf3ab6f819304c9fe7c"
    cases = json.loads(TRAIN.read_text())
    selected = PREPARE.select_balanced_cases(cases)
    assert [case["id"] for case in selected] == EXPECTED_IDS
    assert PREPARE.compact_ids_sha256(EXPECTED_IDS) == PREPARE.EXPECTED_IDS_SHA256
    assert len({case["base_id"] for case in selected}) == 24
    assert Counter(case["query_record_index"] for case in selected) == Counter({i: 3 for i in range(8)})
    assert Counter(case["answer"] for case in selected) == Counter({color: 3 for color in PREPARE.COLORS})
    assert Counter((case["bucket"], case["placement"]) for case in selected) == Counter({
        (bucket, placement): 2 for bucket in PREPARE.BUCKETS for placement in PREPARE.PLACEMENTS
    })


def test_capture_manifest_requires_exact_case_order_and_geometry() -> None:
    cases = json.loads(TRAIN.read_text())
    manifest = json.loads(CAPTURES.read_text())
    PREPARE.validate_capture_manifest(cases, manifest)
    wrong = copy.deepcopy(manifest)
    wrong["captures"][0], wrong["captures"][1] = wrong["captures"][1], wrong["captures"][0]
    with pytest.raises(ValueError, match="order or geometry"):
        PREPARE.validate_capture_manifest(cases, wrong)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source", "/different/source-model"),
        ("target", "/different/target-model"),
        ("alignment", "different"),
        ("source_attention", "eager"),
        ("train_cases_sha256", "0" * 64),
        ("checkpoint_sha256", "fe6b451e" + "0" * 56),
    ],
)
def test_capture_manifest_rejects_identity_mutation(field: str, value: str) -> None:
    cases = json.loads(TRAIN.read_text())
    manifest = json.loads(CAPTURES.read_text())
    manifest["identity"][field] = value
    with pytest.raises(ValueError, match="model, alignment, attention, cases, or original checkpoint"):
        PREPARE.validate_capture_manifest(cases, manifest)


def test_raw_input_loader_binds_all_files_before_parse(tmp_path: Path) -> None:
    inputs = PREPARE.load_verified_inputs(TRAIN, DATA_MANIFEST, CAPTURES)
    assert inputs.bindings == {
        "train_cases": {"path": str(TRAIN.resolve()), "bytes": TRAIN.stat().st_size,
                        "sha256": PREPARE.TRAIN_CASES_SHA256},
        "data_manifest": {"path": str(DATA_MANIFEST.resolve()), "bytes": DATA_MANIFEST.stat().st_size,
                          "sha256": PREPARE.DATA_MANIFEST_SHA256},
        "capture_manifest": {"path": str(CAPTURES.resolve()), "bytes": CAPTURES.stat().st_size,
                             "sha256": PREPARE.CAPTURE_MANIFEST_SHA256},
    }
    PREPARE.verify_inputs(inputs)
    mutated = PREPARE.load_verified_inputs(TRAIN, DATA_MANIFEST, CAPTURES)
    mutated.cases[0]["answer"] = "mutated"
    with pytest.raises(ValueError, match="after parse: train_cases"):
        PREPARE.verify_inputs(mutated)
    for index, original in enumerate((TRAIN, DATA_MANIFEST, CAPTURES)):
        changed = tmp_path / f"changed-{index}.json"
        changed.write_bytes(original.read_bytes() + b" ")
        paths = [TRAIN, DATA_MANIFEST, CAPTURES]
        paths[index] = changed
        with pytest.raises(ValueError, match="before parse"):
            PREPARE.load_verified_inputs(*paths)


def test_prepare_metadata_records_case_provenance_and_zero_filler_placement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    case = {
        "id": "case", "base_id": "base", "bucket": 90, "placement": "before",
        "query_record_index": 0, "answer": "red", "target_prefix_tokens": 1,
        "base_facts_sha256": "base-facts", "wrong_facts_sha256": "wrong-facts",
        "filler_count": 0, "prefix": "prefix",
    }
    inputs = PREPARE.VerifiedInputs(
        [case], {}, {"captures": [{"case_id": "case", "index": 7, "path": "capture"}]}, {},
    )
    monkeypatch.setattr(PREPARE, "verify_inputs", lambda _inputs: None)
    monkeypatch.setattr(PREPARE, "validate_capture_manifest", lambda *_args: None)
    monkeypatch.setattr(PREPARE, "select_balanced_cases", lambda _cases: [case])
    monkeypatch.setattr(PREPARE, "derive_token_rows", lambda *_args, **_kwargs: {"row_count": 1})
    metadata = PREPARE.prepare_metadata(
        inputs, lambda _text: {"input_ids": [1], "offset_mapping": [[0, 1]]},
        special_token_ids=[151643],
    )
    row = metadata["cases"][0]
    assert row["base_facts_sha256"] == "base-facts"
    assert row["wrong_facts_sha256"] == "wrong-facts"
    assert row["filler_count"] == 0 and row["placement_effective"] is False
    assert metadata["excluded_target_special_token_ids"] == [151643]


def span_fixture() -> tuple[dict, list[int], list[list[int]], tuple[int, int]]:
    facts = [{"name": f"name{i}", "color": f"color{i}"} for i in range(8)]
    prefix = "header filler words here\n" + "\n".join(
        f"The {fact['name']} box is {fact['color']}." for fact in facts
    ) + "\ntrailer filler words here"
    line = "The name0 box is color0."
    start = prefix.index(line)
    end = start + len(line)
    offsets = [[0, 0], [0, 6], [7, 13], [14, 20]]
    offsets.extend([[start - 1, start + 3], [start + 3, end - 2], [end - 2, end + 1]])
    for fact in facts[1:]:
        other = f"The {fact['name']} box is {fact['color']}."
        other_start = prefix.index(other)
        offsets.append([other_start, other_start + len(other)])
    offsets.extend([[len(prefix) - 25, len(prefix) - 18],
                    [len(prefix) - 17, len(prefix) - 10],
                    [len(prefix) - 9, len(prefix)]])
    ids = list(range(100, 100 + len(offsets)))
    case = {
        "facts": facts, "query_record_index": 0, "answer": "color0", "prefix": prefix,
        "target_prefix_tokens": len(ids),
        "target_prefix_ids_sha256": hashlib.sha256(
            json.dumps(ids, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    return case, ids, offsets, (start, end)


def test_span_boundaries_select_whole_rows_and_nonfact_control_is_disjoint() -> None:
    case, ids, offsets, interval = span_fixture()
    result = PREPARE.derive_token_rows(case, ids, offsets, special_token_ids=[999])
    assert result["fact_char_span"] == list(interval)
    assert result["queried_rows"] == [4, 5, 6]
    assert result["row_count"] == 3
    assert result["control_kind"] == "matched-nonfact-token-rows"
    assert result["control_can_include_headers_and_instructions"] is True
    assert 0 not in result["nonfact_control_rows"]  # special token has [0, 0]
    assert set(result["nonfact_control_rows"]).isdisjoint(result["queried_rows"])
    assert len(result["nonfact_control_rows"]) == len(result["queried_rows"])
    fact_intervals = []
    for fact in case["facts"]:
        text = f"The {fact['name']} box is {fact['color']}."
        begin = case["prefix"].index(text)
        fact_intervals.append((begin, begin + len(text)))
    for row in result["nonfact_control_rows"]:
        begin, end = offsets[row]
        assert not any(begin < stop and end > start for start, stop in fact_intervals)
    ranked = list(zip(result["nonfact_control_twice_center_distances"],
                      result["nonfact_control_rank_order"], strict=True))
    assert ranked == sorted(ranked)


def test_zero_offsets_never_supply_insufficient_filler() -> None:
    case, ids, offsets, _interval = span_fixture()
    offsets = [[0, 0] for _ in offsets]
    with pytest.raises(ValueError, match="queried fact has no"):
        PREPARE.derive_token_rows(case, ids, offsets, special_token_ids=[999])


@pytest.mark.parametrize("bad", [[[1]], [[3, 2]], [[0, 10_000]], [[0.0, 1]], [[True, 1]]])
def test_invalid_offset_mapping_is_rejected(bad: list[list[object]]) -> None:
    case, ids, offsets, _interval = span_fixture()
    object_offsets: list[list[object]] = [list(pair) for pair in offsets]
    object_offsets[0:1] = bad
    with pytest.raises(ValueError, match="offset"):
        PREPARE.derive_token_rows(case, ids, object_offsets, special_token_ids=[999])


def test_nonzero_offset_special_ids_are_excluded_from_query_and_control() -> None:
    case, ids, offsets, _interval = span_fixture()
    ids[4] = 151644  # overlaps the queried fact with a nonzero offset
    ids[1] = 151645  # otherwise eligible nonfact row with a nonzero offset
    case["target_prefix_ids_sha256"] = hashlib.sha256(
        json.dumps(ids, separators=(",", ":")).encode()
    ).hexdigest()
    result = PREPARE.derive_token_rows(
        case, ids, offsets, special_token_ids=list(range(151643, 151657)),
    )
    assert 4 not in result["queried_rows"]
    assert 1 not in result["nonfact_control_rows"]
    assert 0 not in result["nonfact_control_rows"]  # ordinary ID, but zero offset


@pytest.mark.parametrize("special_ids", [[], [True], [1.0], ["1"]])
def test_invalid_or_empty_special_ids_fail_closed(special_ids: list[object]) -> None:
    case, ids, offsets, _interval = span_fixture()
    with pytest.raises(ValueError, match="all_special_ids"):
        PREPARE.derive_token_rows(case, ids, offsets, special_token_ids=special_ids)


def test_missing_special_ids_is_a_required_api_argument() -> None:
    case, ids, offsets, _interval = span_fixture()
    with pytest.raises(TypeError):
        PREPARE.derive_token_rows(case, ids, offsets)


def test_kv_transplant_copies_both_all_heads_and_layers_without_aliasing() -> None:
    predicted = tuple(
        (torch.full((2, 3, 7, 4), float(layer)),
         torch.full((2, 3, 7, 4), float(layer + 10)))
        for layer in range(2)
    )
    donor = tuple(
        (torch.full((2, 3, 7, 4), float(layer + 100)),
         torch.full((2, 3, 7, 4), float(layer + 200)))
        for layer in range(2)
    )
    output = PREPARE.transplant_kv(predicted, donor, [1, 5])
    for layer, ((out_k, out_v), (pred_k, pred_v), (donor_k, donor_v)) in enumerate(
        zip(output, predicted, donor, strict=True)
    ):
        assert out_k.shape == pred_k.shape and out_v.shape == pred_v.shape
        assert torch.equal(out_k[..., [1, 5], :], donor_k[..., [1, 5], :])
        assert torch.equal(out_v[..., [1, 5], :], donor_v[..., [1, 5], :])
        assert torch.equal(out_k[..., [0, 2, 3, 4, 6], :], pred_k[..., [0, 2, 3, 4, 6], :])
        assert torch.equal(out_v[..., [0, 2, 3, 4, 6], :], pred_v[..., [0, 2, 3, 4, 6], :])
        assert out_k.data_ptr() not in {pred_k.data_ptr(), donor_k.data_ptr()}, layer
        assert out_v.data_ptr() not in {pred_v.data_ptr(), donor_v.data_ptr()}, layer
    output[0][0][..., 0, :] = -999
    assert not torch.any(predicted[0][0][..., 0, :] == -999)


@pytest.mark.parametrize("rows", [[7], [-1], [1, 1], [1.9], [True], ["1"]])
def test_kv_transplant_rejects_bad_row_indices(rows: list[object]) -> None:
    cache = ((torch.zeros(1, 2, 7, 3), torch.zeros(1, 2, 7, 3)),)
    with pytest.raises((IndexError, ValueError)):
        PREPARE.transplant_kv(cache, cache, rows)


def test_kv_transplant_rejects_dtype_mismatch_in_either_half_or_layer() -> None:
    predicted = (
        (torch.zeros(1, 2, 4, 3), torch.zeros(1, 2, 4, 3)),
        (torch.zeros(1, 2, 4, 3), torch.zeros(1, 2, 4, 3)),
    )
    donor_bad_value = (
        (torch.zeros(1, 2, 4, 3), torch.zeros(1, 2, 4, 3, dtype=torch.float64)),
        predicted[1],
    )
    with pytest.raises(ValueError, match="dtype or device"):
        PREPARE.transplant_kv(predicted, donor_bad_value, [1])
    donor_bad_later_layer = (
        predicted[0],
        (torch.zeros(1, 2, 4, 3, dtype=torch.float64),
         torch.zeros(1, 2, 4, 3, dtype=torch.float64)),
    )
    with pytest.raises(ValueError, match="layer 1"):
        PREPARE.transplant_kv(predicted, donor_bad_later_layer, [1])
