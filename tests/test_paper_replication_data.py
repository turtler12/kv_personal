from __future__ import annotations

from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest


ROOT = Path(__file__).parents[1]
MODULE_PATH = ROOT / "research" / "paper_replication" / "prepare_data.py"
SPEC = importlib.util.spec_from_file_location(
    "paper_replication_prepare_data", MODULE_PATH
)
assert SPEC and SPEC.loader
data = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = data
SPEC.loader.exec_module(data)


class FakeTokenizer:
    eos_token = "<|im_end|>"

    @staticmethod
    def encode(text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return list(text.encode())


class RecognizedBoundaryTokenizer(FakeTokenizer):
    all_special_tokens = ["<|im_start|>", "<|im_end|>"]


class NonAdditiveBoundaryTokenizer(RecognizedBoundaryTokenizer):
    @staticmethod
    def encode(text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        if text == "<|im_end|>\n<|im_start|>":
            return [999]
        return list(text.encode())


def test_packed_token_fast_path_requires_an_additive_special_token_boundary() -> None:
    assert data._packed_boundary_is_additive(RecognizedBoundaryTokenizer())
    assert not data._packed_boundary_is_additive(NonAdditiveBoundaryTokenizer())
    assert not data._packed_boundary_is_additive(FakeTokenizer())


def test_packed_candidate_count_uses_exact_fallback_for_nonadditive_tokenizer() -> None:
    tokenizer = NonAdditiveBoundaryTokenizer()
    candidate = "<|im_end|>\n<|im_start|>"
    assert data._packed_candidate_token_count(
        tokenizer,
        candidate,
        prefix_tokens=10,
        chunk_tokens=20,
        additive_boundary=False,
    ) == 1
    assert data._packed_candidate_token_count(
        tokenizer,
        candidate,
        prefix_tokens=10,
        chunk_tokens=20,
        additive_boundary=True,
    ) == 30


def _source_ids(split: str, count: int, seed: int) -> list[str]:
    values = []
    candidate = 0
    while len(values) < count:
        source_id = f"conversation-{candidate}"
        if data.identity_split(source_id, seed) == split:
            values.append(source_id)
        candidate += 1
    return values


def _nemotron(source_id: str, mode: str) -> Any:
    final = {
        "role": "assistant",
        "content": "The final answer is four, with enough explanatory text for packing.",
    }
    if mode == "reasoning_on":
        final["reasoning_content"] = "Two plus two is four."
    messages = (
        {"role": "system", "content": "Be accurate and concise."},
        {"role": "user", "content": "Remember that the marker is blue."},
        {
            "role": "assistant",
            "content": "I will remember the marker.",
            "reasoning_content": "SECRET PRIOR REASONING",
        },
        {"role": "user", "content": "What is two plus two?"},
        final,
    )
    digest = data.sha256_bytes(data.canonical_json(messages).encode())
    return data.NemotronRecord(source_id, source_id, mode, messages, digest)


def _with_heldout_prefix_tokens(record: Any, target: int, seed: int) -> Any:
    current = data.token_count(
        RecognizedBoundaryTokenizer(),
        data._heldout_wire(record, RecognizedBoundaryTokenizer(), seed)[0],
    )
    assert current < target
    messages = [dict(message) for message in record.messages]
    messages[0]["content"] += "x" * (target - current)
    digest = data.sha256_bytes(data.canonical_json(messages).encode())
    adjusted = data.NemotronRecord(
        record.source_id,
        record.source_identity,
        record.mode,
        tuple(messages),
        digest,
    )
    assert data.token_count(
        RecognizedBoundaryTokenizer(),
        data._heldout_wire(adjusted, RecognizedBoundaryTokenizer(), seed)[0],
    ) == target
    return adjusted


def test_packed_infeasible_hashed_anchor_cycles_to_feasible_anchor() -> None:
    seed = 37
    source_ids = _source_ids("train", 5, seed)
    records = [
        _nemotron(source_id, mode)
        for source_id in source_ids
        for mode in ("reasoning_off", "reasoning_on")
    ]
    original_anchor_ids = {}
    adjusted = []
    for mode in ("reasoning_off", "reasoning_on"):
        mode_records = sorted(
            (record for record in records if record.mode == mode),
            key=lambda item: data.stable_hash(
                "source-order", seed, "train", mode, item.source_id
            ),
        )
        anchor_index = int(
            data.stable_hash("packed-anchor", seed, "stage1", mode, 0), 16
        ) % len(mode_records)
        original_anchor_ids[mode] = mode_records[anchor_index].source_id
        for record in mode_records:
            adjusted.append(
                    _with_heldout_prefix_tokens(record, 999, seed)
                if record.source_id == original_anchor_ids[mode]
                else record
            )
    config = data.KVLingoConfig(
        seed=seed,
        stage1_count=4,
        stage2_count=0,
        dev_count=0,
        eval_count=0,
        natural_min_tokens=1,
        natural_max_tokens=2_000,
        packed_min_tokens=500,
        packed_max_tokens=1_000,
    )

    rows, audit = data.build_kvlingo_rows(
        adjusted, RecognizedBoundaryTokenizer(), config
    )

    packed = [row for row in rows if row["layout"] == "packed"]
    assert len(packed) == 2
    for row in packed:
        fallback = row["construction"]["anchor_fallback"]
        assert fallback["original_source_id"] == original_anchor_ids[
            "reasoning_" + row["reasoning"]
        ]
        assert fallback["selected_source_id"] != fallback["original_source_id"]
        assert fallback["cyclic_steps"] > 0
        assert fallback["reason"] == "no distinct full filler fits original anchor"
    fallback_audit = audit["sampling_deviations"]["packed_anchor_fallback"]
    assert fallback_audit["count"] == 2
    assert {
        (row["original_source_id"], row["selected_source_id"], row["reason"])
        for row in fallback_audit["rows"]
    } == {
        (
            fallback["original_source_id"],
            fallback["selected_source_id"],
            "no distinct full filler fits original anchor",
        )
        for fallback in (row["construction"]["anchor_fallback"] for row in packed)
    }


def test_packed_additive_fast_path_preserves_exact_fallback_corpus() -> None:
    seed = 29
    records = [
        _nemotron(source_id, mode)
        for source_id in _source_ids("train", 6, seed)
        for mode in ("reasoning_off", "reasoning_on")
    ]
    config = data.KVLingoConfig(
        seed=seed,
        stage1_count=4,
        stage2_count=0,
        dev_count=0,
        eval_count=0,
        natural_min_tokens=1,
        natural_max_tokens=1_000,
        packed_min_tokens=500,
        packed_max_tokens=2_000,
    )

    fallback = data.build_kvlingo_rows(records, FakeTokenizer(), config)
    fast = data.build_kvlingo_rows(records, RecognizedBoundaryTokenizer(), config)

    assert fast == fallback
    assert all(
        "anchor_fallback" not in row["construction"]
        for row in fast[0]
        if row["layout"] == "packed"
    )


def test_kvlingo_is_balanced_split_safe_and_has_qwen_reasoning_boundaries() -> None:
    seed = 41
    records = []
    for split in ("train", "dev", "eval"):
        for source_id in _source_ids(split, 5 if split == "train" else 3, seed):
            records.extend(
                _nemotron(source_id, mode) for mode in ("reasoning_off", "reasoning_on")
            )
    config = data.KVLingoConfig(
        seed=seed,
        stage1_count=4,
        stage2_count=4,
        dev_count=4,
        eval_count=4,
        natural_min_tokens=1,
        natural_max_tokens=1_000,
        packed_min_tokens=500,
        packed_max_tokens=2_000,
    )
    rows, audit = data.build_kvlingo_rows(records, FakeTokenizer(), config)

    assert len(rows) == 16
    for split, stage, count in (
        ("train", "stage1", 4),
        ("train", "stage2", 4),
        ("dev", "validation", 4),
        ("eval", "evaluation", 4),
    ):
        cohort = [
            row for row in rows if row["split"] == split and row["stage"] == stage
        ]
        assert len(cohort) == count
        assert Counter(row["layout"] for row in cohort) == {"natural": 2, "packed": 2}
        assert Counter(row["reasoning"] for row in cohort) == {"off": 2, "on": 2}

    identities = {
        split: {
            source_id
            for row in rows
            if row["split"] == split
            for source_id in row["source_ids"]
        }
        for split in ("train", "dev", "eval")
    }
    assert identities["train"].isdisjoint(identities["dev"])
    assert identities["train"].isdisjoint(identities["eval"])
    assert identities["dev"].isdisjoint(identities["eval"])
    stage1_natural = {
        row["source_ids"][0]
        for row in rows
        if row["stage"] == "stage1" and row["layout"] == "natural"
    }
    stage2_natural = {
        row["source_ids"][0]
        for row in rows
        if row["stage"] == "stage2" and row["layout"] == "natural"
    }
    assert stage1_natural & stage2_natural
    assert all("SECRET PRIOR REASONING" not in row["prefix"] for row in rows)
    assert all(
        row["prefix"].endswith("<think>\n\n</think>\n\n")
        for row in rows
        if row["reasoning"] == "off"
    )
    assert all(
        row["prefix"].endswith("<|im_start|>assistant\n")
        and row["continuation"].startswith("<think>\n")
        and "</think>" in row["continuation"]
        for row in rows
        if row["reasoning"] == "on"
    )
    assert all(
        "<think>\n\n</think>\n\nI will remember" not in row["prefix"] for row in rows
    )
    assert all(row["continuation"].endswith(FakeTokenizer.eos_token) for row in rows)
    assert all(
        row["construction"]["distinct_conversations"] >= 2
        for row in rows
        if row["layout"] == "packed"
    )
    assert audit["identity_splits"]["train"]["count"] > 0
    bin_audit = audit["sampling_deviations"]["natural_bin_audit"]
    assert len(bin_audit) == 8
    assert all(
        isinstance(value["empty_target_bins"], int) for value in bin_audit.values()
    )
    assert all(
        isinstance(value["selected_bin_count_variance"], float)
        for value in bin_audit.values()
    )
    assert (
        "same train identity stream"
        in audit["sampling_deviations"]["stage_stream_policy"]
    )


def test_nemotron_loader_deduplicates_ids_and_text_and_synthesizes_missing_ids(
    tmp_path: Path,
) -> None:
    def raw(source_id: str | None, mode: str, marker: str) -> dict:
        record = {
            "reasoning": mode.removeprefix("reasoning_"),
            "messages": [
                {"role": "user", "content": f"Question {marker}"},
                {"role": "assistant", "content": f"Answer {marker}"},
            ],
        }
        if mode == "reasoning_on":
            record["messages"][-1]["reasoning_content"] = f"Reason {marker}"
        if source_id is not None:
            record["uuid"] = source_id
        return record

    def with_empty_system(record: dict) -> dict:
        record = json.loads(json.dumps(record))
        record["messages"].insert(0, {"role": "system", "content": ""})
        return record

    def with_empty_user(record: dict) -> dict:
        record = json.loads(json.dumps(record))
        record["messages"][0]["content"] = ""
        return record

    paths = {}
    for mode in ("reasoning_off", "reasoning_on"):
        path = tmp_path / f"{mode}.jsonl"
        source_id = "off-id" if mode == "reasoning_off" else "on-id"
        rows = [
            raw(source_id, mode, "one"),
            raw(source_id, mode, "two"),
            raw(None, mode, "three"),
            with_empty_system(raw(f"{mode}-empty-system", mode, "four")),
            with_empty_user(raw(f"{mode}-empty-user", mode, "five")),
        ]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        paths[mode] = path
    records, audit = data.load_nemotron_records(paths)
    assert len(records) == 6
    assert audit["sampling_deviations"]["reasoning_off.duplicate_id"] == 1
    assert audit["sampling_deviations"]["reasoning_on.missing_id_used_text_hash"] == 1
    assert (
        audit["sampling_deviations"][
            "reasoning_off.message_census.empty_system_content_accepted"
        ]
        == 1
    )
    assert (
        audit["sampling_deviations"]["reasoning_on.message_census.empty_user_content"]
        == 1
    )
    assert audit["sampling_deviations"]["reasoning_on.valid_messages"] == 4
    assert any(record.source_id.startswith("sha256:") for record in records)
    empty_system_record = next(
        record for record in records if record.source_id == "reasoning_off-empty-system"
    )
    rendered_prefix, _continuation, _construction = data.render_natural(
        empty_system_record, FakeTokenizer(), seed=0
    )
    assert rendered_prefix.startswith("<|im_start|>system\n<|im_end|>\n")
    public_identities = {
        (record.mode, record.source_identity)
        for record in records
        if record.messages[0]["content"] == "Question one"
    }
    assert len({identity for _, identity in public_identities}) == 1


def test_empty_system_rows_fill_bounded_candidate_pools_with_explicit_census(
    tmp_path: Path,
) -> None:
    paths = {}
    for mode in ("reasoning_off", "reasoning_on"):
        path = tmp_path / f"{mode}.jsonl"
        rows = []
        for index in range(100):
            assistant = {"role": "assistant", "content": f"Answer {index}"}
            if mode == "reasoning_on":
                assistant["reasoning_content"] = f"Reason {index}"
            rows.append(
                {
                    "uuid": f"{mode}-{index}",
                    "reasoning": mode.removeprefix("reasoning_"),
                    "messages": [
                        {"role": "system", "content": ""},
                        {"role": "user", "content": f"Question {index}"},
                        assistant,
                    ],
                }
            )
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        paths[mode] = path

    records, audit = data.load_nemotron_records(
        paths,
        seed=7,
        pool_caps={"train": 5, "dev": 3, "eval": 2},
    )
    assert Counter(record.mode for record in records) == {
        "reasoning_off": 10,
        "reasoning_on": 10,
    }
    census = audit["sampling_deviations"]
    for mode in ("reasoning_off", "reasoning_on"):
        assert census[f"{mode}.streamed"] == 100
        assert census[f"{mode}.valid_messages"] == 100
        assert census[f"{mode}.eligible_unique_records"] == 100
        assert census[f"{mode}.message_census.empty_system_content_accepted"] == 100
        assert census[f"{mode}.train.bounded_pool_retained"] == 5
        assert census[f"{mode}.dev.bounded_pool_retained"] == 3
        assert census[f"{mode}.eval.bounded_pool_retained"] == 2
        assert census[f"{mode}.train.bounded_pool_shortfall"] == 0
        assert census[f"{mode}.dev.bounded_pool_shortfall"] == 0
        assert census[f"{mode}.eval.bounded_pool_shortfall"] == 0


def _hotpot(index: int, *, include_id: bool = True) -> dict:
    row = {
        "question": f"Which item is number {index}?",
        "answer": f"item-{index}",
        "context": {
            "title": [f"Title {index}", "Reference"],
            "sentences": [[f"Item {index} is documented."], ["A supporting sentence."]],
        },
    }
    if include_id:
        row["_id"] = f"hotpot-{index}"
    return row


def _openr1(index: int, *, include_id: bool = True) -> dict:
    row = {"problem": f"Compute {index} + 1.", "solution": str(index + 1)}
    if include_id:
        row["id"] = f"openr1-{index}"
    return row


def test_heterofold_omits_calibration_gold_and_keeps_fresh_balanced_eval() -> None:
    config = data.HeteroFoldConfig(
        seed=11, train_per_dataset=3, dev_per_dataset=2, eval_total=2
    )
    hotpot = [_hotpot(index, include_id=index != 0) for index in range(10)]
    openr1 = [_openr1(index, include_id=index != 0) for index in range(10)]
    hotpot_duplicate = json.loads(json.dumps(hotpot[1]))
    hotpot_duplicate["_id"] = "different-id-same-public-text"
    hotpot.append(hotpot_duplicate)
    rows, audit = data.build_heterofold_rows(
        hotpot,
        openr1,
        config,
        {"hotpotqa": "hotpot-sha", "openr1": "openr1-sha"},
    )

    assert Counter((row["split"], row["dataset"]) for row in rows) == {
        ("train", "hotpotqa"): 3,
        ("dev", "hotpotqa"): 2,
        ("eval", "hotpotqa"): 1,
        ("train", "openr1"): 3,
        ("dev", "openr1"): 2,
        ("eval", "openr1"): 1,
    }
    assert all("eval_answer" not in row for row in rows if row["split"] != "eval")
    assert all("eval_answer" in row for row in rows if row["split"] == "eval")
    assert len({row["identity_sha256"] for row in rows}) == len(rows)
    openr1_rows = [row for row in rows if row["dataset"] == "openr1"]
    assert {row["question"] for row in openr1_rows} == {"Solve the problem above."}
    assert all(row["source_revision"] in {"hotpot-sha", "openr1-sha"} for row in rows)
    assert {row["source_split"] for row in rows} == {"train"}
    assert audit["stream_census"]["hotpotqa"]["missing_id_used_text_hash"] == 1
    assert audit["stream_census"]["hotpotqa"]["duplicate_text"] == 1


def test_artifact_writer_is_deterministic_and_refuses_overwrite(tmp_path: Path) -> None:
    rows = [
        {"id": "b", "prefix": "p2", "continuation": "c2", "split": "train", "extra": 2},
        {"id": "a", "prefix": "p1", "continuation": "c1", "split": "dev", "extra": 1},
    ]
    output = tmp_path / "rows.jsonl"
    manifest = tmp_path / "manifest.json"
    data._write_artifacts(rows, output, manifest, {"schema": "fixture"})
    document = json.loads(manifest.read_text())
    assert document["artifact"]["sha256"] == data.sha256_bytes(output.read_bytes())
    assert [json.loads(line)["id"] for line in output.read_text().splitlines()] == [
        "b",
        "a",
    ]
    train_core = {"id": "b", "prefix": "p2", "continuation": "c2", "split": "train"}
    expected_split_hash = data.sha256_bytes(
        (data.canonical_json(train_core) + "\n").encode()
    )
    assert document["artifact"]["split_sha256"]["train"] == expected_split_hash
    with pytest.raises(ValueError, match="refusing to overwrite"):
        data._write_artifacts(rows, output, manifest, {"schema": "fixture"})


def test_file_metadata_streams_large_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "source.jsonl"
    payload = b"one\ntwo\n"
    path.write_bytes(payload)

    def forbidden_read_bytes(self: Path) -> bytes:
        raise AssertionError("read_bytes would materialize the multi-GB source")

    monkeypatch.setattr(Path, "read_bytes", forbidden_read_bytes)
    assert data.file_metadata(path) == {
        "path": str(path),
        "bytes": len(payload),
        "sha256": data.sha256_bytes(payload),
    }


def test_count_contracts_fail_closed() -> None:
    with pytest.raises(ValueError, match="divisible by 4"):
        data.build_kvlingo_rows(
            [],
            FakeTokenizer(),
            data.KVLingoConfig(
                stage1_count=2, stage2_count=0, dev_count=0, eval_count=0
            ),
        )
    with pytest.raises(ValueError, match="insufficient unique"):
        data.build_heterofold_rows(
            [_hotpot(0)],
            [_openr1(0)],
            data.HeteroFoldConfig(train_per_dataset=2, dev_per_dataset=0, eval_total=0),
            {"hotpotqa": "a", "openr1": "b"},
        )
