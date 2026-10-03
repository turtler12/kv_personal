from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch


SCRIPT = Path(__file__).with_name("curriculum_data.py")
SPEC = importlib.util.spec_from_file_location("curriculum_data", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
DATA = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = DATA
SPEC.loader.exec_module(DATA)

GEOMETRY = DATA.CaptureGeometry(2, 3, 4, 5)


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(character) for character in text]


def capture(tokens: int, source_tokens: int | None = None) -> dict[str, Any]:
    return {
        "source": torch.arange(2 * tokens * 3, dtype=torch.bfloat16).reshape(2, tokens, 3),
        "target": torch.arange(4 * tokens * 5, dtype=torch.bfloat16).reshape(4, tokens, 5),
        "source_tokens": source_tokens or tokens + 2,
        "target_tokens": tokens,
    }


def make_sequence(tmp_path: Path, count: int = 2):
    entries = []
    expected_ids = []
    originals = []
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    for index in range(count):
        case_id = f"case-{index}"
        value = capture(index + 2)
        path = shard_dir / f"{index:05d}.pt"
        torch.save(value, path)
        entries.append(DATA.capture_manifest_entry(
            path, root=tmp_path, index=index, case_id=case_id,
            capture=value, geometry=GEOMETRY,
        ))
        expected_ids.append(case_id)
        originals.append(value)
    manifest = {
        "schema": DATA.CAPTURE_SCHEMA,
        "identity": {"test": True},
        "captures": entries,
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    return manifest_path, expected_ids, originals


def test_disk_sequence_verifies_and_loads_independent_shards(tmp_path):
    manifest_path, expected_ids, originals = make_sequence(tmp_path)
    sequence = DATA.DiskCaptureSequence(
        manifest_path, expected_case_ids=expected_ids, geometry=GEOMETRY
    )
    assert len(sequence) == 2
    assert torch.equal(sequence[0]["source"], originals[0]["source"])
    first = sequence[0]
    second = sequence[0]
    assert first is not second and first["source"] is not second["source"]
    assert torch.equal(sequence[-1]["target"], originals[-1]["target"])
    with pytest.raises(IndexError):
        _ = sequence[2]
    with pytest.raises(TypeError, match="slices are disabled"):
        _ = sequence[:]


def test_disk_sequence_rechecks_sha_on_every_access(tmp_path):
    manifest_path, expected_ids, _ = make_sequence(tmp_path, count=1)
    sequence = DATA.DiskCaptureSequence(
        manifest_path, expected_case_ids=expected_ids, geometry=GEOMETRY
    )
    entry = json.loads(manifest_path.read_text())["captures"][0]
    shard = tmp_path / entry["path"]
    payload = bytearray(shard.read_bytes())
    payload[len(payload) // 2] ^= 1
    shard.write_bytes(payload)
    assert shard.stat().st_size == entry["bytes"]
    with pytest.raises(ValueError, match="SHA-256 differ"):
        _ = sequence[0]


def test_manifest_fails_on_order_hash_geometry_dtype_and_token_drift(tmp_path):
    manifest_path, expected_ids, _ = make_sequence(tmp_path)
    manifest = json.loads(manifest_path.read_text())

    manifest["captures"][0]["case_id"] = "wrong-order"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="expected order"):
        DATA.verify_capture_manifest(
            manifest_path, expected_case_ids=expected_ids, geometry=GEOMETRY
        )

    manifest["captures"][0]["case_id"] = expected_ids[0]
    manifest["captures"][0]["source"]["dtype"] = "torch.float32"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="dtype"):
        DATA.verify_capture_manifest(
            manifest_path, expected_case_ids=expected_ids, geometry=GEOMETRY
        )

    manifest["captures"][0]["source"]["dtype"] = "torch.bfloat16"
    manifest["captures"][0]["target_tokens"] += 1
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="token counts"):
        DATA.verify_capture_manifest(
            manifest_path, expected_case_ids=expected_ids, geometry=GEOMETRY
        )

    manifest["captures"][0]["target_tokens"] -= 1
    shard = tmp_path / manifest["captures"][0]["path"]
    with shard.open("ab") as stream:
        stream.write(b"drift")
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="bytes or SHA-256"):
        DATA.verify_capture_manifest(
            manifest_path, expected_case_ids=expected_ids, geometry=GEOMETRY
        )


def frozen_enumerator(case):
    questions = []
    for item in case["facts"]:
        suffix = DATA.QUESTION_RE.sub(
            f"What color is the {item['name']} box?", case["suffix"]
        )
        questions.append({**case, "suffix": suffix, "answer": item["color"]})
    return questions


def evaluation_case() -> dict[str, Any]:
    names = ("cedar", "maple", "pine", "oak", "elm", "birch", "ash", "willow")
    colors = ("red", "blue", "green", "yellow", "white", "black", "purple", "orange")
    wrong = ("blue", "red", "green", "yellow", "white", "black", "purple", "orange")
    return {
        "id": "dev-t0512",
        "bucket": 512,
        "prefix": " ".join(f"The {name} box is {color}." for name, color in zip(names, colors, strict=True)),
        "wrong_prefix": " ".join(f"The {name} box is {color}." for name, color in zip(names, wrong, strict=True)),
        "suffix": "<user>What color is the cedar box?</user>",
        "empty": "<system>rules</system><user>What color is the cedar box?</user>",
        "answer": "red",
        "wrong_answer": "blue",
        "facts": [{"name": name, "color": color} for name, color in zip(names, colors, strict=True)],
        "wrong_facts": [{"name": name, "color": color} for name, color in zip(names, wrong, strict=True)],
    }


def test_all_query_expansion_builds_fresh_counterfactual_and_updates_empty_prompt():
    tokenizer = CharacterTokenizer()
    expanded = DATA.expand_dev_questions(
        [evaluation_case()], frozen_enumerator,
        source_tokenizer=tokenizer, target_tokenizer=tokenizer,
    )
    assert len(expanded) == 8
    assert len({case["id"] for case in expanded}) == 8
    assert [case["evaluation_query_index"] for case in expanded] == list(range(8))
    by_index = {case["evaluation_query_index"]: case for case in expanded}
    assert by_index[0]["answer"] == "red" and by_index[0]["wrong_answer"] == "blue"
    assert by_index[1]["answer"] == "blue" and by_index[1]["wrong_answer"] == "red"
    for case in expanded:
        name = case["facts"][case["evaluation_query_index"]]["name"]
        assert f"What color is the {name} box?" in case["suffix"]
        assert f"What color is the {name} box?" in case["empty"]
        assert case["bucket"] == 512
        assert case["answer"] != case["wrong_answer"]
        assert case["wrong_prefix"] != evaluation_case()["prefix"]
        changed = [
            index for index, (original, wrong) in enumerate(
                zip(case["facts"], case["wrong_facts"], strict=True)
            ) if original != wrong
        ]
        assert changed == sorted([
            case["evaluation_query_index"], case["counterfactual_swap_record_index"]
        ])


def test_all_query_expansion_rejects_bad_enumerator_or_fact_order():
    case = evaluation_case()
    tokenizer = CharacterTokenizer()
    with pytest.raises(ValueError, match="exactly eight"):
        DATA.expand_dev_questions(
            [case], lambda value: frozen_enumerator(value)[:7],
            source_tokenizer=tokenizer, target_tokenizer=tokenizer,
        )
    case["facts"][1]["name"] = case["facts"][0]["name"]
    with pytest.raises(ValueError, match="duplicate name"):
        DATA.expand_dev_questions(
            [case], frozen_enumerator,
            source_tokenizer=tokenizer, target_tokenizer=tokenizer,
        )


def test_real_data_v2_expands_all_256_length_safe_counterfactuals():
    transformers = pytest.importorskip("transformers")
    curriculum_root = SCRIPT.parent.parent
    cross_family = curriculum_root.parent
    config = json.loads(
        (cross_family / "mps-train-v8-lower-lr" / "config.json").read_text()
    )
    source_path, target_path = Path(config["source"]), Path(config["target"])
    if not source_path.exists() or not target_path.exists():
        pytest.skip("frozen local tokenizer snapshots are unavailable")
    source_tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(source_path), local_files_only=True, trust_remote_code=False
    )
    target_tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(target_path), local_files_only=True, trust_remote_code=False
    )
    training_path = cross_family / "mps-heldout-v3" / "execution-training.py"
    training_spec = importlib.util.spec_from_file_location(
        "frozen_curriculum_training", training_path
    )
    assert training_spec is not None and training_spec.loader is not None
    training = importlib.util.module_from_spec(training_spec)
    sys.modules[training_spec.name] = training
    training_spec.loader.exec_module(training)
    dev = json.loads((curriculum_root / "data-v2" / "dev-cases.json").read_text())
    expanded = DATA.expand_dev_questions(
        dev, training.enumerate_training_questions,
        source_tokenizer=source_tokenizer, target_tokenizer=target_tokenizer,
    )
    assert len(expanded) == 256
    assert len({case["id"] for case in expanded}) == 256
    assert all(case["answer"] != case["wrong_answer"] for case in expanded)
    assert all(case["prefix"] != case["wrong_prefix"] for case in expanded)
    assert all(
        case["target_suffix_tokens"]
        == len(target_tokenizer.encode(case["suffix"], add_special_tokens=False))
        for case in expanded
    )
    assert {
        bucket: sum(case["bucket"] == bucket for case in expanded)
        for bucket in (90, 256, 512, 1024)
    } == {90: 64, 256: 64, 512: 64, 1024: 64}


class FakeExperiment:
    def source_features(self, prefix):
        if prefix == "raise":
            raise RuntimeError("source failed")
        return torch.ones(2, 3), 7, 5


def test_source_zero_is_physical_and_restored_after_success_and_failure():
    experiment = FakeExperiment()
    assert "source_features" not in vars(experiment)
    with DATA.source_zero_before_mapper(experiment):
        features, source_tokens, target_tokens = experiment.source_features("ok")
        assert torch.count_nonzero(features) == 0
        assert (source_tokens, target_tokens) == (7, 5)
        with pytest.raises(RuntimeError, match="source failed"):
            experiment.source_features("raise")
    assert "source_features" not in vars(experiment)
    assert torch.count_nonzero(experiment.source_features("ok")[0]) == 6

    with pytest.raises(RuntimeError, match="evaluation failed"):
        with DATA.source_zero_before_mapper(experiment):
            raise RuntimeError("evaluation failed")
    assert "source_features" not in vars(experiment)
    assert torch.count_nonzero(experiment.source_features("ok")[0]) == 6
