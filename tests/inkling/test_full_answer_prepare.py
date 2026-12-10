"""Frozen cohort, restart integrity, and the teacher-forced preparation boundary."""

import json
from types import SimpleNamespace

import pytest
import torch

from kvt_vllm.inkling_periodic_aux import positions
from kvt_vllm.inkling_transfer import digest, file_digest
from scripts import inkling_full_answer_prepare as prep
from scripts.inkling_full_answer_train import load_example


def make_row(uid, split, pilot, prefix=70):
    ids = [i % 23 for i in range(prefix + 1024 + 9)]
    head = 4
    pos = positions(prefix, head)
    return dict(
        uid=uid,
        split=split,
        pilot=pilot,
        input_ids=ids,
        prefix_length=prefix,
        context_end=prefix + 1024,
        input_ids_sha256=digest(ids),
        native_head_tokens=head,
        compact_positions=pos,
        compact_prefix_ids=[ids[i] for i in pos],
        native_suffix_ids=ids[prefix:],
    )


def corpus(tmp_path, rows):
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return dict(
        format="inkling-full-answer-data-v1",
        complete=True,
        policy={"native_document_tail": 1024},
        data_sha256=file_digest(path),
        split={"pilot": 2, "train": 3, "heldout": 1},
    ), path


def test_canary_and_pilot_reuse_full_rows(tmp_path):
    rows = [
        make_row("train1", "train", True, 85),
        make_row("val", "heldout", False, 90),
        make_row("train2", "train", True),
        make_row("full-only", "train", False),
    ]
    frozen, path = corpus(tmp_path, rows)
    assert prep.select_rows(frozen, path, "canary") == [rows[2], rows[1]]
    assert prep.select_rows(frozen, path, "pilot") == rows[:3]
    assert prep.select_rows(frozen, path, "full") == rows
    path.write_text(" ")
    with pytest.raises(ValueError, match="hash"):
        prep.select_rows(frozen, path, "pilot")


@pytest.mark.parametrize("change", ["native_tail", "positions", "split", "repeated", "bypass"])
def test_invalid_input_stops_before_model_load(tmp_path, change):
    rows = [
        make_row("t1", "train", True),
        make_row("t2", "train", True),
        make_row("v", "heldout", False),
        make_row("f", "train", False),
    ]
    if change == "native_tail":
        rows[0]["context_end"] -= 1
    elif change == "positions":
        rows[1]["compact_positions"].pop()
    elif change == "split":
        rows[-1]["split"] = "heldout"
    elif change == "repeated":
        rows[1]["uid"] = rows[0]["uid"]
    else:
        rows[0] = make_row("too_short", "train", True, prefix=60)
    frozen, path = corpus(tmp_path, rows)
    with pytest.raises(ValueError):
        prep.select_rows(frozen, path, "full")


def test_restart_rejects_foreign_or_corrupt_tensors(tmp_path):
    row = make_row("p", "train", True)
    spec = {"stage": "features"}
    assert prep.verified(tmp_path, row, spec) is None
    prep.persist(tmp_path, row, spec, torch.ones(2))
    target = prep.verified(tmp_path, row, spec)
    assert torch.equal(torch.load(target, weights_only=True), torch.ones(2))
    with pytest.raises(ValueError, match="foreign"):
        prep.verified(tmp_path, row, {"stage": "different"})
    target.write_bytes(b"x")
    with pytest.raises(ValueError, match="differs"):
        prep.verified(tmp_path, row, spec)


def test_assemble_passes_original_compact_and_shifted_native_answer(tmp_path, monkeypatch):
    from kvt_vllm import inkling_full_answer_receiver as native

    for s in ("answers", "features", "assemble"):
        (tmp_path / s).mkdir()
    common = {"answers": {"stage": "answers"}, "features": {"stage": "features"}}
    row = make_row("test-real-boundary", "heldout", False)
    prefix = row["input_ids"][: row["prefix_length"]]
    answers = [7, 9, 2]
    phi = torch.randn(len(row["compact_prefix_ids"]), 128)
    prep.persist(tmp_path / "answers", row, common["answers"], {"answer_ids": answers})
    prep.persist(
        tmp_path / "features", row, common["features"], {"features": phi, "original_prefix_sha256": digest(prefix)}
    )
    captures = []

    class Receiver:
        def capture(self, ids):
            captures.append(ids)
            return {"prefix": list(ids)}

        def logits(self, state, tokens, *, logits_to_keep):
            assert state["prefix"] == prefix and tokens == row["native_suffix_ids"] + answers[:-1]
            return torch.ones(logits_to_keep, 24)

    def loader(path, **kwargs):
        assert kwargs["devices"] == ["cuda:0"] and kwargs["prefill_chunk_size"] == 64
        return Receiver()

    monkeypatch.setattr(native, "load_receiver", loader)
    args = SimpleNamespace(
        model="Small",
        device_map="auto",
        receiver_devices=["cuda:0"],
        expert_storage="device",
        prefill_chunk_size=64,
        output=tmp_path,
        phase="canary",
    )
    manifest = {"models": {"small": {"revision": "pin"}}, "data_sha256": "corpus"}
    for _ in range(2):
        prep.assemble(args, manifest, [row], tmp_path / "assemble", {"parent": "same-parent"}, common)
    assert captures == [prefix, row["compact_prefix_ids"]]
    result = json.loads((tmp_path / "assemble/canary-manifest.json").read_text())
    assert result["rows"][0]["split"] == "validation"
    value = load_example(tmp_path / "assemble", result["rows"][0])
    assert value["suffix_ids"][value["answer_start"]] == row["input_ids"][-1]
    assert value["answer_ids"] == answers and torch.equal(value["features"], phi)


def test_local_model_metadata_is_bound_to_revision(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text("{}")
    monkeypatch.setitem(prep.MODEL_FILES, "test", {config.name: file_digest(config)})
    prep.verify_model_metadata(tmp_path, "test")
    config.write_text('{"wrong":true}')
    with pytest.raises(ValueError, match="differs from released revision"):
        prep.verify_model_metadata(tmp_path, "test")
