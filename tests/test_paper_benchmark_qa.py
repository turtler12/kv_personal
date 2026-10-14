from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).parents[1]
MODULE_PATH = ROOT / "research" / "paper_replication" / "benchmark_qa.py"
SPEC = importlib.util.spec_from_file_location("paper_benchmark_qa", MODULE_PATH)
assert SPEC and SPEC.loader
qa = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = qa
SPEC.loader.exec_module(qa)


def _source(dataset: str, index: int, *, source_id: bool = True) -> dict:
    row = {
        "input": f"What is item {index}?",
        "context": f"Item {index} is the blue object. The red object is a distractor.",
        "answers": [f"item {index}", f"the item {index}"],
        "length": 12,
        "dataset": dataset,
    }
    if source_id:
        row["_id"] = f"{dataset}-{index}"
    return row


def test_official_prompt_partition_reconstructs_qasper_and_hotpotqa() -> None:
    for dataset in qa.DATASETS:
        shared, suffix = qa.split_prompt(dataset, "CONTEXT", "QUESTION")
        assert shared + suffix == qa.PROMPTS[dataset].format(
            context="CONTEXT", input="QUESTION"
        )
        assert shared.endswith("CONTEXT")
        assert "QUESTION" not in shared
        assert suffix.endswith("Answer:")


def test_prepare_cases_freezes_balanced_rows_and_labels_smoke() -> None:
    streams = {
        dataset: [_source(dataset, index, source_id=index != 0) for index in range(4)]
        for dataset in qa.DATASETS
    }
    cases, audit = qa.prepare_cases(
        streams, resolved_revision="resolved-sha", limit=3
    )
    assert audit["scope"] == "smoke"
    assert audit["counts"] == {"hotpotqa": 3, "qasper": 3}
    assert audit["sampling_deviations"] == {
        "hotpotqa.missing_id_used_hash": 1,
        "qasper.missing_id_used_hash": 1,
    }
    assert len({case["id"] for case in cases}) == 6
    assert {case["source_revision"] for case in cases} == {"resolved-sha"}
    assert {
        case["max_new_tokens"] for case in cases if case["dataset"] == "qasper"
    } == {128}
    assert {
        case["max_new_tokens"] for case in cases if case["dataset"] == "hotpotqa"
    } == {32}
    assert all("answers" in case and case["case_sha256"] for case in cases)


def test_prepare_cases_fails_closed_if_official_count_is_short() -> None:
    streams = {dataset: [_source(dataset, 0)] for dataset in qa.DATASETS}
    with pytest.raises(ValueError, match="requested 200 official rows"):
        qa.prepare_cases(streams, resolved_revision="sha")


def test_official_normalization_and_max_reference_token_f1() -> None:
    assert qa.normalize_answer(" The, Blue Object! ") == "blue object"
    assert qa.token_f1("blue object", "the blue object") == 1.0
    assert qa.token_f1("blue item", "blue object") == pytest.approx(0.5)
    assert qa.max_reference_f1("blue object", ["red", "the blue object"]) == 1.0


def _generation(case_id: str, dataset: str, mapped: str, native: str, control: str) -> dict:
    return {
        "id": case_id,
        "dataset": dataset,
        "answers": ["blue object", "the blue object"],
        "outputs": {"mapped": mapped, "native": native, "no_context": control},
    }


def test_scoring_is_paired_deterministic_and_maxes_references() -> None:
    rows = [
        _generation("q1", "qasper", "blue object", "blue", "red"),
        _generation("q2", "qasper", "the blue object", "red", "red"),
        _generation("h1", "hotpotqa", "red", "blue object", "red"),
        _generation("h2", "hotpotqa", "blue object", "blue object", "red"),
    ]
    first = qa.score_generations(rows, bootstrap_samples=200, bootstrap_seed=7)
    second = qa.score_generations(rows, bootstrap_samples=200, bootstrap_seed=7)
    assert first == second
    assert first["overall"]["count"] == 4
    assert first["overall"]["f1"]["mapped"] == 75.0
    assert first["by_dataset"]["qasper"]["f1"]["mapped"] == 100.0
    interval = first["overall"]["paired_bootstrap_95_ci"]["mapped_minus_native"]
    assert interval[0] <= first["overall"]["paired_delta_f1"]["mapped_minus_native"] <= interval[1]


def test_prefill_contract_forbids_receiver_context_prefill_on_mapped() -> None:
    contract = qa.prefill_contract(
        {
            "front_ids": [1, 2],
            "receiver_ids": list(range(50)),
            "sender_ids": list(range(48)),
            "suffix_ids": [3, 4, 5],
        }
    )
    assert contract["native"]["receiver_context_prefill_tokens"] == 50
    assert contract["mapped"]["receiver_context_prefill_tokens"] == 0
    assert contract["no_context"]["receiver_context_prefill_tokens"] == 0
    assert contract["mapped"]["receiver_front_tokens"] == 2


def test_generation_path_never_captures_receiver_context_for_mapped() -> None:
    import torch

    class Tokenizer:
        @staticmethod
        def decode(ids, **_kwargs):
            return "answer"

    class Core:
        @staticmethod
        def encode_with_offsets(_tokenizer, text):
            return list(range(1, len(text) + 1)), [
                (index, index + 1) for index in range(len(text))
            ]

        @staticmethod
        def shared_boundary_alignment(_sender, receiver):
            return list(range(len(receiver)))

        @staticmethod
        def apply_folded_map(_entry, features):
            return features

    class Sender:
        layers = [object()]
        kv_width = 1

        @staticmethod
        def capture(ids):
            values = torch.arange(len(ids), dtype=torch.float32)[:, None]
            return {"k": [values], "v": [values]}

    class GenerationConfig:
        eos_token_id = 1

    class Outer:
        generation_config = GenerationConfig()

    class Receiver:
        layers = [object()]
        kv_width = 1
        outer = Outer()

        def __init__(self):
            self.capture_calls = []
            self.forward_calls = []

        def capture(self, ids):
            self.capture_calls.append(list(ids))
            values = torch.zeros((len(ids), 1), dtype=torch.float32)
            return {"k": [values], "v": [values]}

        @staticmethod
        def native_cache(raw):
            return {"raw_length": raw["k"][0].shape[0]}

        def forward(self, ids, cache=None):
            self.forward_calls.append((list(ids), cache))
            logits = torch.zeros((1, len(ids), 3))
            logits[0, -1, 1] = 1
            return logits, cache

    case = {
        "id": "case",
        "dataset": "hotpotqa",
        "case_sha256": "case-sha",
        "shared_text": "context",
        "question_suffix": "question",
        "answers": ["answer"],
        "max_new_tokens": 1,
    }
    folded = {
        "neighbors": [[0]],
        "maps": {"k": [{}], "v": [{}]},
    }
    framing = type("Framing", (), {"front": (99,), "back": (98,)})()
    receiver = Receiver()
    row = qa._generate_case(
        case, folded, Sender(), receiver, Tokenizer(), Tokenizer(), framing, Core()
    )
    context_ids = list(range(1, len(case["shared_text"]) + 1))
    suffix_ids = list(range(1, len(case["question_suffix"]) + 1)) + [98]
    assert receiver.capture_calls == [[99]]
    assert receiver.forward_calls[0][0] == suffix_ids
    assert receiver.forward_calls[1][0] == [99] + context_ids + suffix_ids
    assert receiver.forward_calls[2][0] == [99] + suffix_ids
    assert row["prefill_contract"]["mapped"]["receiver_context_prefill_tokens"] == 0


def test_cpu_fp32_runtime_preserves_legacy_mapping_math() -> None:
    import torch

    class Core:
        @staticmethod
        def apply_folded_map(entry, features):
            return (features.float() / entry["rms"]) @ entry["affine"] + entry["bias"]

    source = {
        kind: [
            torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
        ]
        for kind in ("k", "v")
    }
    entry = {
        "rms": torch.tensor(2.0),
        "affine": torch.arange(12, dtype=torch.float32).reshape(4, 3) / 10,
        "bias": torch.tensor([0.1, 0.2, 0.3]),
    }
    folded = {
        "neighbors": [[0, 1]],
        "maps": {kind: [entry] for kind in ("k", "v")},
    }
    observed = qa._map_capture(source, [1, 0], folded, Core())
    features = torch.cat((source["k"][0][[1, 0]], source["k"][1][[1, 0]]), dim=-1)
    expected = Core.apply_folded_map(entry, features).to(torch.bfloat16)
    assert torch.equal(observed["k"][0], expected)
    assert observed["k"][0].device.type == "cpu"


def test_receiver_bf16_runtime_matches_folded_batch_mapper() -> None:
    import torch

    mapper_class = qa._load_folded_batch_mapper()
    entry = {
        "rms": torch.tensor(2.0),
        "affine": torch.arange(12, dtype=torch.float32).reshape(4, 3) / 10,
        "bias": torch.tensor([0.1, 0.2, 0.3]),
    }
    folded = {
        "format": "heterofold-folded-v1",
        "geometry": {
            "source_layers": 2,
            "receiver_layers": 1,
            "source_width": 2,
            "receiver_width": 3,
        },
        "neighbors": [[0, 1]],
        "maps": {kind: [entry] for kind in ("k", "v")},
    }
    source = {
        kind: [
            torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
        ]
        for kind in ("k", "v")
    }
    mapper = mapper_class(folded, torch.device("cpu"), torch.bfloat16)
    observed = qa._map_capture(source, [1, 0], folded, object(), mapper)
    expected = mapper.map_layer(
        {kind: [tensor.unsqueeze(0) for tensor in source[kind]] for kind in ("k", "v")},
        torch.tensor([[1, 0]]),
        0,
        "k",
    ).squeeze(0)
    assert torch.equal(observed["k"][0], expected)
    assert observed["k"][0].dtype == torch.bfloat16


def test_join_raw_moves_native_front_to_mapped_device_and_dtype() -> None:
    import torch

    left = {kind: [torch.ones((1, 2), dtype=torch.float32)] for kind in ("k", "v")}
    right = {
        kind: [torch.empty((2, 2), dtype=torch.bfloat16, device="meta")]
        for kind in ("k", "v")
    }
    joined = qa._join_raw(left, right)
    assert joined["k"][0].device.type == "meta"
    assert joined["k"][0].dtype == torch.bfloat16
    assert joined["k"][0].shape == (3, 2)


def test_map_runtime_metadata_and_resume_identity_differ(tmp_path: Path) -> None:
    import torch

    entry = {
        "rms": torch.ones(()),
        "affine": torch.eye(2),
        "bias": torch.zeros(2),
    }
    folded = {
        "format": "heterofold-folded-v1",
        "geometry": {
            "source_layers": 1,
            "receiver_layers": 1,
            "source_width": 2,
            "receiver_width": 2,
        },
        "neighbors": [[0]],
        "maps": {kind: [entry] for kind in ("k", "v")},
    }
    legacy_mapper, legacy = qa.prepare_map_runtime("cpu-fp32", folded, "cpu")
    bf16_mapper, bf16 = qa.prepare_map_runtime("receiver-bf16", folded, "cpu")
    assert legacy_mapper is None
    assert bf16_mapper is not None
    assert legacy["runtime_map_dtype"] == "torch.float32"
    assert bf16["runtime_map_dtype"] == "torch.bfloat16"
    assert bf16["checkpoint_cast_at_load"] is True
    assert bf16["runtime_parameter_bytes"] * 2 == bf16["checkpoint_parameter_bytes"]
    assert legacy != bf16
    metadata_path = tmp_path / "raw.jsonl.metadata.json"
    metadata_path.write_text(
        qa.canonical_json({"identity": {"map_runtime": legacy}})
    )
    qa.validate_resume_identity(metadata_path, {"map_runtime": legacy})
    with pytest.raises(ValueError, match="resume identity differs"):
        qa.validate_resume_identity(metadata_path, {"map_runtime": bf16})


def test_paper_decoding_protocol_and_common_random_numbers_are_explicit() -> None:
    import torch

    protocol = qa.decoding_protocol("paper-sampling", 123)
    assert protocol["temperature"] == 0.6
    assert protocol["top_p"] == 0.95
    assert protocol["top_k"] == 20
    assert "paper does not publish" in protocol["seed_status"]
    assert "common random numbers" in protocol["arm_coupling"]

    logits = torch.tensor([0.1, 0.2, 0.3, 0.4])
    sequences = []
    for _arm in qa.ARMS:
        generator = torch.Generator().manual_seed(qa._case_seed("case", 123))
        sequences.append(
            [qa._sample_token(logits, protocol, generator) for _ in range(12)]
        )
    assert sequences[0] == sequences[1] == sequences[2]
    assert qa.decoding_protocol("greedy", 123)["name"] == "greedy"


def test_folded_identity_matches_weights_and_native_framing(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    (model_path / "weights.safetensors").write_bytes(b"weights")

    class Config:
        _name_or_path = "fixture"
        _commit_hash = "commit"
        model_type = "fixture-type"

    class Outer:
        config = Config()

    class Frozen:
        outer = Outer()
        layers = [object(), object()]
        kv_width = 4

    framing = type("Framing", (), {"front": (1, 2), "back": (3,)})()
    identity = qa._model_identity(str(model_path), Frozen())
    folded = {
        "identity": {
            "sender": identity,
            "receiver": identity,
            "protocol": {"front": [1, 2], "back": [3], "plain_text": False},
        }
    }
    qa.validate_folded_identity(
        folded, str(model_path), str(model_path), Frozen(), Frozen(), framing
    )
    folded["identity"]["protocol"]["front"] = [9]
    with pytest.raises(ValueError, match="framing"):
        qa.validate_folded_identity(
            folded, str(model_path), str(model_path), Frozen(), Frozen(), framing
        )


def test_resume_repairs_only_partial_tail_and_rejects_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    complete = {"id": "a", "case_sha256": "sha-a"}
    path.write_bytes((qa.canonical_json(complete) + "\n" + '{"id":"partial').encode())
    assert qa.recover_jsonl(path) == [complete]
    assert path.read_text() == qa.canonical_json(complete) + "\n"

    with path.open("a", encoding="utf-8") as handle:
        handle.write(qa.canonical_json(complete))
    assert qa.recover_jsonl(path) == [complete, complete]
    assert path.read_bytes().endswith(b"\n")
    with pytest.raises(ValueError, match="duplicate resumed generation ID"):
        qa.validate_resume_rows([complete, complete], {"a": "sha-a"})


def test_resume_rejects_malformed_newline_terminated_row(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    path.write_text('{"id": broken}\n')
    with pytest.raises(ValueError, match="malformed durable JSONL row"):
        qa.recover_jsonl(path)


def test_jsonl_artifact_is_canonical_and_content_addressable(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    rows = [{"id": "b", "value": 2}, {"id": "a", "value": 1}]
    qa.write_jsonl(path, rows)
    assert qa.read_jsonl(path) == rows
    expected = "".join(qa.canonical_json(row) + "\n" for row in rows).encode()
    assert qa.file_metadata(path)["sha256"] == qa.sha256_bytes(expected)
    with pytest.raises(ValueError, match="refusing to overwrite"):
        qa.write_jsonl(path, rows)


def test_official_archive_reads_only_exact_task_members(tmp_path: Path) -> None:
    import json
    from zipfile import ZipFile

    path = tmp_path / "data.zip"
    with ZipFile(path, "w") as archive:
        for dataset in qa.DATASETS:
            archive.writestr(f"data/{dataset}.jsonl", json.dumps(_source(dataset, 1)) + "\n")
        archive.writestr("../../outside", "never extracted")
        archive.writestr("data/qasper_e.jsonl", "different benchmark")
    streams, members = qa.read_official_archive(path)
    assert set(streams) == set(qa.DATASETS)
    assert streams["qasper"] == [_source("qasper", 1)]
    assert all(member["rows"] == 1 and len(member["sha256"]) == 64 for member in members)
    assert sorted(item.name for item in tmp_path.iterdir()) == ["data.zip"]


def test_cli_marks_limits_as_smoke() -> None:
    parser = qa.build_parser()
    prepare = parser.parse_args(
        ["prepare", "--output", "cases.jsonl", "--manifest", "manifest.json", "--limit", "2"]
    )
    run = parser.parse_args(
        [
            "run", "--cases", "cases.jsonl", "--manifest", "manifest.json",
            "--folded-map", "map.pt", "--sender-model", "sender",
            "--receiver-model", "receiver", "--output", "raw.jsonl",
            "--report", "report.json", "--limit", "1",
        ]
    )
    assert prepare.limit == 2
    assert run.limit == 1
    assert run.map_runtime == "cpu-fp32"
    bf16 = parser.parse_args(
        [
            "run", "--cases", "cases.jsonl", "--manifest", "manifest.json",
            "--folded-map", "map.pt", "--sender-model", "sender",
            "--receiver-model", "receiver", "--output", "raw.jsonl",
            "--report", "report.json", "--map-runtime", "receiver-bf16",
        ]
    )
    assert bf16.map_runtime == "receiver-bf16"
