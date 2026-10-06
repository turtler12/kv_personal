"""CPU fixtures exercise real frozen sparse math and immutable audit boundaries."""
from __future__ import annotations

from collections import Counter
import copy
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


audit = load("alignment_identifiability_test_subject", HERE / "audit_alignment_identifiability_v1.py")
alignment = load("alignment_identifiability_real_production", REPO / audit.ALIGNMENT)


def geometry(source: list[Any], target: list[Any], ids: list[int]) -> list[dict[str, Any]]:
    end = max([offset[1] for offset in source + target], default=0)
    plan = alignment.token_overlap_plan(source, target, text_length=end)
    return audit.row_geometry(plan, source, target, ids)


def test_split_source_token_distinct_target_ids_have_exact_collision() -> None:
    rows = geometry([(0, 4)], [(0, 1), (1, 4)], [20, 21])
    result = audit.region_stats(rows, [0, 1])
    assert result["distinct_id_collision_rows"] == 2
    assert result["collision_groups"] == 1
    assert result["lookahead_mass"] == 1
    assert result["equal_endpoint_mass"] == 1
    assert result["early_endpoint_mass"] == 0
    assert audit.region_stats(geometry([(0, 4)], [(0, 1), (1, 4)], [20, 20]), [0, 1])["collision_groups"] == 0


def test_merged_target_averages_multiple_causal_endpoints() -> None:
    result = audit.region_stats(geometry([(0, 2), (2, 4)], [(0, 4)], [20]), [0])
    assert result["multi_source_rows"] == 1
    assert result["early_endpoint_mass"] == .5
    assert result["equal_endpoint_mass"] == .5
    assert result["lookahead_mass"] == 0


def test_duplicate_source_offsets_and_zero_width_specials() -> None:
    rows = geometry([(0, 0), (0, 4), (0, 4)], [(0, 0), (0, 1), (1, 4)], [0, 20, 21])
    result = audit.region_stats(rows, [0, 1, 2])
    assert result["zero_width_rows"] == 1
    assert result["endpoint_rows"] == 2
    assert result["multi_source_rows"] == 2
    assert sum(result[key] for key in audit.MASSES) == 2
    assert result["distinct_id_collision_rows"] == 2


def test_weight_comparison_is_exact_not_tolerance_based() -> None:
    plan = alignment.SparseTokenAlignment(
        torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1]),
        torch.tensor([.5, .5, .50000006, .49999994]), 2, 2,
    )
    result = audit.region_stats(audit.row_geometry(plan, [(0, 4), (0, 4)], [(0, 2), (2, 4)], [4, 5]), [0, 1])
    assert result["collision_groups"] == 0


class CharacterTokenizer:
    is_fast = True

    def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
        assert kwargs == {"add_special_tokens": False, "return_offsets_mapping": True}
        return {"input_ids": [ord(char) for char in text],
                "offset_mapping": [(index, index + 1) for index in range(len(text))]}


COLORS = ["red", "tan", "sky", "ink", "pea", "ash", "jet", "ice"]
PERMUTATION = [7, 6, 5, 4, 3, 2, 1, 0]


def prefix(label: str, colors: list[str]) -> str:
    return label + "\n" + " | ".join(f"The {chr(97 + i)} box is {color}." for i, color in enumerate(colors)) + "\nEND"


def test_fact_regions_cover_whole_sentences_and_no_prior_for_first() -> None:
    text = prefix("filler", COLORS)
    result = audit.prefix_geometry(text, CharacterTokenizer(), CharacterTokenizer(), alignment)
    assert [value["rows"] for value in result["fact_regions"]] == [len(match.group(0)) for match in audit.facts(text)]
    assert audit.question_record(result, 0, case_id="allowed-id", outcomes=[]) ["preceding_fact"] is None
    assert audit.question_record(result, 1, case_id="allowed-id", outcomes=[]) ["preceding_fact"] == result["fact_regions"][0]
    assert "input_ids" not in json.dumps(result)
    assert text not in json.dumps(result)


def test_permutation_changes_only_fact_spans() -> None:
    text = prefix("filler", COLORS)
    changed = audit.permute(text, PERMUTATION)
    assert audit.FACT.sub("FACT", changed) == audit.FACT.sub("FACT", text)
    assert [match.group(0) for match in audit.facts(changed)] == [match.group(0) for match in audit.facts(text)][::-1]


@pytest.mark.parametrize("permutation", [list(range(8)), [1, 0, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 0], [False, 6, 5, 4, 3, 2, 1, 7]])
def test_invalid_permutation_refuses(permutation: list[int]) -> None:
    with pytest.raises(ValueError, match="permutation"):
        audit.permute(prefix("filler", COLORS), permutation)


@pytest.fixture(scope="module")
def product() -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    schedule, augmentations, cases, rows = [], [], [], []
    wrong = [COLORS[1], COLORS[0], *COLORS[2:]]
    for update in range(1, 129):
        length = audit.LENGTHS[(update - 1) // 32]
        case = {"prefix": prefix(f"training{update}", COLORS), "wrong_prefix": prefix(f"training{update}", wrong)}
        base = f"training-base-{update}"
        contexts = [case["prefix"], case["wrong_prefix"], audit.permute(case["prefix"], PERMUTATION), audit.permute(case["wrong_prefix"], PERMUTATION)]
        schedule.append({"update": update, "assigned_length": length, "base_id": base, "case": case})
        augmentations.append({"update": update, "assigned_length": length, "base_id_sha256": hashlib.sha256(base.encode()).hexdigest(),
                              "context_order": list(audit.CONTEXTS), "permutation": PERMUTATION,
                              "source_tokens": [len(text) for text in contexts], "target_tokens": [len(text) for text in contexts],
                              "context_prefix_sha256": [hashlib.sha256(text.encode()).hexdigest() for text in contexts]})
    for length in audit.LENGTHS:
        for group in range(8):
            base = f"development-{length}-{group}"
            for query in range(8):
                case = {"id": f"{base}-q{query}", "base_id": base, "bucket": length,
                        "prefix": prefix(base, COLORS), "wrong_prefix": prefix(base, wrong),
                        "suffix": f"What color is the {chr(97 + query)} box?", "answer": COLORS[query], "wrong_answer": wrong[query]}
                cases.append(case)
                for arm in ("native", "dense", "sparse", "wrong_native", "wrong_source"):
                    for repeat in range(3):
                        active = wrong if arm.startswith("wrong") else COLORS
                        answer = active[query - 1] if query == 1 and arm in {"dense", "wrong_source"} else active[query]
                        rows.append({"case": case["id"], "arm": arm, "repeat": repeat, "answer": answer, "terminated": True,
                                     "correct": answer == COLORS[query], "counterfactual_correct": answer == wrong[query],
                                     "counterfactual_answer_changed": query < 2})
    return schedule, augmentations, cases, rows


def collect_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, product: tuple[list[Any], list[Any], list[Any], list[Any]]) -> list[Any]:
    schedule, augmentations, cases, rows = product
    mapped = {"schedule.json": schedule, "record-order-augmentations.json": augmentations, "paired-cases.json": cases}
    monkeypatch.setattr(audit, "read", lambda path: mapped[path.name])
    path = tmp_path / audit.EVALUATION / "development/paired-rows.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(json.dumps(row) for row in rows))
    return audit.collect(tmp_path, CharacterTokenizer(), CharacterTokenizer(), alignment)


def test_complete_product_is_deduped_by_prefix_and_keeps_all_outcomes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, product: Any) -> None:
    records = collect_fixture(tmp_path, monkeypatch, product)
    assert Counter(record["split"] for record in records) == {"train": 512, "development": 64}
    assert len({record["prefix_sha256"] for record in records}) == 576
    assert all(question["outcomes"] is None and question["case_id"] is None for record in records[:512] for question in record["questions"])
    dev = records[512:]
    assert sum(len(question["outcomes"]) for record in dev for question in record["questions"]) == 1280
    assert sum(question["counterfactual_answer_changed"] for record in dev for question in record["questions"]) == 128
    summary = audit.aggregate(records)
    assert sum(item["all_tokens"]["rows"] for item in summary["contexts_by_length"]) == sum(item["target_tokens"] for item in records)
    assert sum(item["questions"] for item in summary["question_outcome_strata"] if item["outcome"] == "unscored") == 4096
    errors = [item for item in summary["question_outcome_strata"] if item["outcome"] == "error"]
    assert sum(item["questions"] for item in errors) == 64
    assert sum(item["preceding_record_color_errors"] for item in errors) == 64
    serialized = json.dumps(records)
    for private in ("input_ids", "offset_mapping", "wrong_answer", "What color", "The a box", "training-base-1"):
        assert private not in serialized


@pytest.mark.parametrize("mutation", ["missing_case", "duplicate_row", "changed_flag", "changed_outcome", "prefix_binding"])
def test_product_mutations_refuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, product: Any, mutation: str) -> None:
    changed = copy.deepcopy(product)
    if mutation == "missing_case":
        changed[2].pop()
    elif mutation == "duplicate_row":
        changed[3][1] = changed[3][0]
    elif mutation == "changed_flag":
        changed[3][0]["counterfactual_answer_changed"] = False
    elif mutation == "changed_outcome":
        changed[3][0]["correct"] = False
    else:
        changed[1][0]["context_prefix_sha256"][0] = "0" * 64
    with pytest.raises(ValueError):
        collect_fixture(tmp_path, monkeypatch, changed)


def test_real_metadata_admission_shape_without_reading_private_payloads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Actual retrieved proof keys drive a metadata-only original-host filesystem stub."""
    root = audit.ROOT
    evidence = HERE / "remote-evidence"
    strict = json.loads((evidence / audit.EVALUATION / "independent-development-validation.json").read_text())
    completed = json.loads((evidence / audit.EVALUATION / "audits-v2/completed-cpu-audits.json").read_text())
    production = json.loads((HERE / "deployment-manifest-v10.json").read_text())
    public = json.loads((evidence / "public-model-manifest.json").read_text())
    prepared = json.loads((evidence / "record-order-v1/prepare/independent-audit.json").read_text())
    proof = completed["record_order_augmentation_validation"]
    hashes = {root / "src-v10/deployment-manifest.json": audit.PRODUCTION_SHA256}
    hashes.update({root / "src-v10" / name: digest for name, digest in production["files"].items()})
    for role in ("source", "target"):
        hashes.update({Path(public[role]["path"]) / item["file"]: item["sha256"] for item in public[role]["files"]})
    hashes.update({root / "record-order-v1/prepare/schedule.json": proof["schedule_sha256"],
                   root / "record-order-v1/prepare/record-order-augmentations.json": proof["record_order_augmentations_sha256"],
                   root / "campaign-v10/data/train.json": prepared["frozen_train_sha256"],
                   root / audit.EVALUATION / "development/paired-cases.json":
                       audit.sha(evidence / "campaign-v13/development/paired-cases.json")})
    observed = []
    original_sha = audit.sha
    def metadata_read(path: Path) -> Any:
        observed.append(path)
        if path == root / "src-v10/deployment-manifest.json":
            return production
        return json.loads((evidence / path.relative_to(root)).read_text())
    def metadata_sha(path: Path) -> str:
        observed.append(path)
        return hashes[path] if path in hashes else original_sha(evidence / path.relative_to(root))
    monkeypatch.setattr(audit, "read", metadata_read)
    monkeypatch.setattr(audit, "sha", metadata_sha)
    monkeypatch.setattr(audit, "require_no_final", lambda path: None)
    result = audit.admission(root)
    assert result["selected_step"] == 96
    assert result["scientific_acceptance_passed"] is False
    assert result["selected_checkpoint_sha256"] == strict["selected_checkpoint_sha256"]
    assert not any(path.suffix in {".pt", ".safetensors"} for path in observed)
    hashes[root / "record-order-v1/config.json"] = "0" * 64
    with pytest.raises(ValueError, match="metadata changed"):
        audit.admission(root)


def test_machine_pin_uses_raw_newline_bytes_and_rejects_noncanonical_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    machine = tmp_path / "machine-id"
    machine.write_bytes(b"toy-host\n")
    assert audit.sha(machine) == hashlib.sha256(b"toy-host\n").hexdigest()
    assert audit.sha(machine) != hashlib.sha256(b"toy-host").hexdigest()
    with pytest.raises(ValueError, match="original host"):
        audit.verify_host(tmp_path)
    monkeypatch.setattr(audit, "sha", lambda path: "0" * 64)
    with pytest.raises(ValueError, match="original host"):
        audit.verify_host(audit.ROOT)


def main_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(audit, "verify_host", lambda root: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(audit, "verify_source", lambda root: {"source_version": audit.SOURCE, "source_manifest_sha256": "a" * 64, "source_sha256": {name: "b" * 64 for name in audit.SOURCE_FILES}})
    monkeypatch.setattr(audit, "admission", lambda root: {"metadata": "bound"})
    def run(root: Path, bindings: dict[str, Any]) -> dict[str, Any]:
        with (root / "h100-campaign.lock").open("a+") as competitor:
            with pytest.raises(BlockingIOError):
                fcntl.flock(competitor.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert bindings == {"metadata": "bound"}
        return {"schema_version": audit.SCHEMA, "validation_passed": True}
    monkeypatch.setattr(audit, "run", run)


def test_main_holds_lock_and_exclusively_binds_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    main_fixture(tmp_path, monkeypatch)
    audit.main()
    out = tmp_path / audit.OUTPUT
    done = audit.read(out / "DONE.json")
    assert done["result_sha256"] == audit.sha(out / "RESULT.json")
    assert done["attempt_reservation_sha256"] == audit.sha(out / "RESERVED.json")
    snapshot = {path.name: path.read_bytes() for path in out.iterdir()}
    with pytest.raises(FileExistsError):
        audit.main()
    assert {path.name: path.read_bytes() for path in out.iterdir()} == snapshot


def test_failure_is_immutable_and_does_not_emit_exception_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    main_fixture(tmp_path, monkeypatch)
    def failing(*args: Any) -> None:
        raise ValueError("PRIVATE_PREFIX_OR_TOKEN_PAYLOAD")
    monkeypatch.setattr(audit, "run", failing)
    with pytest.raises(SystemExit, match="immutable failure"):
        audit.main()
    out = tmp_path / audit.OUTPUT
    failed = audit.read(out / "FAILED.json")
    assert failed["error_type"] == "ValueError"
    assert "PRIVATE" not in (out / "FAILED.json").read_text()
    assert not (out / "DONE.json").exists()
    with pytest.raises(FileExistsError):
        audit.main()


def test_admission_failure_has_no_reservation_and_final_presence_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    main_fixture(tmp_path, monkeypatch)
    def failing(root: Path) -> None:
        raise ValueError("strict audit missing")
    monkeypatch.setattr(audit, "admission", failing)
    with pytest.raises(ValueError, match="strict audit"):
        audit.main()
    assert not (tmp_path / audit.OUTPUT).exists()
    final = tmp_path / audit.EVALUATION / "final"
    final.mkdir(parents=True)
    with pytest.raises(ValueError, match="final"):
        audit.require_no_final(tmp_path)


def test_changed_source_or_occupied_lock_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    main_fixture(tmp_path, monkeypatch)
    with (tmp_path / "h100-campaign.lock").open("a+") as competitor:
        fcntl.flock(competitor.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            audit.main()
    assert not (tmp_path / audit.OUTPUT).exists()
    calls = iter([{"source_version": "original"}, {"source_version": "changed"}])
    monkeypatch.setattr(audit, "verify_source", lambda root: next(calls))
    with pytest.raises(SystemExit):
        audit.main()
    assert (tmp_path / audit.OUTPUT / "FAILED.json").exists()
    assert not (tmp_path / audit.OUTPUT / "RESULT.json").exists()
