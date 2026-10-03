from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).with_name("prepare_heldout.py")
SPEC = importlib.util.spec_from_file_location("prepare_heldout", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
HELDOUT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = HELDOUT
SPEC.loader.exec_module(HELDOUT)


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(character) for character in text]


def refresh_manifest(cases, manifest):
    metadata = {case["id"]: HELDOUT.PREPARE.canonical_sha(case) for case in cases}
    manifest["all_metadata_hashes"] = {
        "cases": metadata,
        "aggregate": HELDOUT.PREPARE.canonical_sha(metadata),
    }
    manifest["cases"] = {
        "heldout-cases.json": HELDOUT.hashlib.sha256(HELDOUT.PREPARE.json_bytes(cases)).hexdigest()
    }
    manifest["factual_identities"] = HELDOUT.factual_identity_summary(cases)


def dataset(tmp_path: Path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    exclusion = tmp_path / "prior-cases.json"
    exclusion.write_text("[]")
    inventory = [HELDOUT._binding(exclusion)]
    cases = []
    for index in range(192):
        query = index % 8
        answer = HELDOUT.COLORS[(index // 8) % 8]
        names = [f"name{index:03d}_{fact}" for fact in range(8)]
        colors = [HELDOUT.COLORS[(index + fact + 1) % 8] for fact in range(8)]
        colors[query] = answer
        other = next(fact for fact, color in enumerate(colors) if fact != query and color != answer)
        wrong_colors = colors.copy()
        wrong_colors[query], wrong_colors[other] = wrong_colors[other], wrong_colors[query]
        facts = list(zip(names, colors, strict=True))
        wrong = list(zip(names, wrong_colors, strict=True))
        base_id = f"heldout-20261007-{index:03d}"
        base_hash = HELDOUT.PREPARE.factual_identity(facts)
        for bucket_index, bucket in enumerate(HELDOUT.TARGET_LENGTHS):
            marker = f"{base_id}-t{bucket:04d}"
            prefix = marker + "x" * (bucket - len(marker))
            wrong_prefix = marker[:-1] + "w" + "x" * (bucket - len(marker))
            case = {
                "id": marker,
                "base_id": base_id,
                "base_facts_sha256": base_hash,
                "base_document_sha256": HELDOUT.PREPARE.canonical_sha(facts),
                "prefix": prefix,
                "suffix": "?",
                "empty": "?",
                "answer": answer,
                "records": 8,
                "wrong_prefix": wrong_prefix,
                "wrong_answer": wrong_colors[query],
                "target_prefix_tokens_requested": bucket,
                "target_prefix_tokens": bucket,
                "target_suffix_tokens": 1,
                "target_empty_tokens": 1,
                "source_prefix_tokens": bucket,
                "bucket": bucket,
                "placement": HELDOUT.PLACEMENTS[(index + bucket_index) % 3],
                "filler_count": 0,
                "query_record_index": query,
                "facts": [{"name": name, "color": color} for name, color in facts],
                "wrong_facts": [{"name": name, "color": color} for name, color in wrong],
                "wrong_facts_sha256": HELDOUT.PREPARE.factual_identity(wrong),
            }
            case.update(HELDOUT._token_metadata(case, CharacterTokenizer(), CharacterTokenizer()))
            cases.append(case)
    manifest = {
        "schema": "cross-family-long-context-heldout/v1",
        "seed": HELDOUT.SEED,
        "exclusions": {
            "inputs": inventory,
            "factual_identities": 0,
            "sorted_factual_identities_sha256": HELDOUT.PREPARE.canonical_sha([]),
        },
    }
    refresh_manifest(cases, manifest)
    return cases, manifest, exclusion


def test_make_base_is_deterministic_and_jointly_orthogonal():
    first = [HELDOUT.make_base(random.Random(20261007), index) for index in range(192)]
    second = [HELDOUT.make_base(random.Random(20261007), index) for index in range(192)]
    assert first == second
    pairs = [
        (base["query_index"], base["facts"][base["query_index"]][1])
        for base in first
    ]
    assert set(pairs) == {(query, color) for query in range(8) for color in HELDOUT.COLORS}
    assert all(pairs.count(pair) == 3 for pair in set(pairs))


def test_validate_data_checks_all_768_geometry_balance_and_correlations(tmp_path):
    cases, manifest, _ = dataset(tmp_path)
    tokenizer = CharacterTokenizer()
    HELDOUT.validate_data(
        cases, manifest, source_tokenizer=tokenizer, target_tokenizer=tokenizer,
    )


def test_validate_data_rejects_prior_fact_leakage(tmp_path):
    cases, manifest, exclusion = dataset(tmp_path)
    exclusion.write_text(json.dumps([{"facts": cases[0]["facts"], "prefix": "prior"}]))
    identities, inventory = HELDOUT.PREPARE.read_exclusion_inputs([exclusion])
    manifest["exclusions"] = {
        "inputs": inventory,
        "factual_identities": len(identities),
        "sorted_factual_identities_sha256": HELDOUT.PREPARE.canonical_sha(sorted(identities)),
    }
    with pytest.raises(ValueError, match="overlaps exclusions"):
        HELDOUT.validate_data(cases, manifest)


def test_validate_data_rejects_joint_balance_and_token_length_drift(tmp_path):
    cases, manifest, _ = dataset(tmp_path)
    for case in cases[:4]:
        case["query_record_index"] = 1
        case["answer"] = case["facts"][1]["color"]
        case["wrong_answer"] = case["wrong_facts"][1]["color"]
    refresh_manifest(cases, manifest)
    with pytest.raises(ValueError, match="orthogonal assignment|jointly balanced"):
        HELDOUT.validate_data(cases, manifest)

    cases, manifest, _ = dataset(tmp_path / "length")
    cases[0]["source_prefix_tokens"] += 1
    refresh_manifest(cases, manifest)
    with pytest.raises(ValueError, match="recorded tokenizer length or ID hash"):
        HELDOUT.validate_data(
            cases, manifest,
            source_tokenizer=CharacterTokenizer(), target_tokenizer=CharacterTokenizer(),
        )

    cases, manifest, _ = dataset(tmp_path / "ids")
    cases[0]["prefix"] = "z" + cases[0]["prefix"][1:]
    refresh_manifest(cases, manifest)
    with pytest.raises(ValueError, match="recorded tokenizer length or ID hash"):
        HELDOUT.validate_data(
            cases, manifest,
            source_tokenizer=CharacterTokenizer(), target_tokenizer=CharacterTokenizer(),
        )


def test_validate_data_rejects_identity_reuse_across_new_bases(tmp_path):
    cases, manifest, _ = dataset(tmp_path)
    first = cases[0]
    for case in cases[4:8]:
        case["facts"] = first["facts"]
        case["wrong_facts"] = first["wrong_facts"]
        case["base_facts_sha256"] = first["base_facts_sha256"]
        case["wrong_facts_sha256"] = first["wrong_facts_sha256"]
        case["answer"] = first["answer"]
        case["wrong_answer"] = first["wrong_answer"]
        case["query_record_index"] = first["query_record_index"]
    refresh_manifest(cases, manifest)
    with pytest.raises(ValueError, match="shared across distinct"):
        HELDOUT.validate_data(cases, manifest)


def test_validate_data_rejects_joint_placement_and_cross_length_fact_drift(tmp_path):
    cases, manifest, _ = dataset(tmp_path)
    first = next(case for case in cases if case["bucket"] == 90 and case["placement"] == "before")
    second = next(case for case in cases if case["bucket"] == 90 and case["placement"] == "after")
    first["placement"], second["placement"] = second["placement"], first["placement"]
    refresh_manifest(cases, manifest)
    with pytest.raises(ValueError, match="one case per filler placement"):
        HELDOUT.validate_data(cases, manifest)

    cases, manifest, _ = dataset(tmp_path / "facts")
    cases[1]["facts"][1], cases[1]["facts"][2] = cases[1]["facts"][2], cases[1]["facts"][1]
    cases[1]["wrong_facts"][1], cases[1]["wrong_facts"][2] = (
        cases[1]["wrong_facts"][2], cases[1]["wrong_facts"][1]
    )
    refresh_manifest(cases, manifest)
    with pytest.raises(ValueError, match="ordered facts"):
        HELDOUT.validate_data(cases, manifest)


def test_validate_data_rejects_bucket_tolerance_and_counterfactual_geometry(tmp_path):
    cases, manifest, _ = dataset(tmp_path)
    cases[0]["target_prefix_tokens"] = cases[0]["bucket"] + 9
    refresh_manifest(cases, manifest)
    with pytest.raises(ValueError, match="nominal bucket tolerance"):
        HELDOUT.validate_data(cases, manifest)

    case = cases[1]
    case["wrong_prefix"] += "x"
    with pytest.raises(ValueError, match="cache geometry"):
        HELDOUT._token_metadata(case, CharacterTokenizer(), CharacterTokenizer())


def test_main_refuses_partial_or_complete_output_overwrite_before_loading_models(tmp_path, monkeypatch):
    output = tmp_path / "data-v1"
    output.mkdir()
    (output / "heldout-cases.json").write_text("frozen")
    monkeypatch.setattr(HELDOUT, "parse_args", lambda: argparse.Namespace(
        source_tokenizer=tmp_path / "source",
        target_tokenizer=tmp_path / "target",
        output=output,
        helper=tmp_path / "helper.py",
        exclude_cases=[],
        checkpoint=tmp_path / "checkpoint.pt",
        selection=tmp_path / "selection.json",
        development_score=tmp_path / "score.json",
        completion_audit=tmp_path / "audit.json",
        child_done=tmp_path / "child-done.json",
        child_exit=tmp_path / "child-exit.json",
        parent_done=tmp_path / "parent-done.json",
        parent_exit=tmp_path / "parent-exit.json",
        supervisor_exit=tmp_path / "supervisor-exit.json",
        process_release=tmp_path / "process-release.json",
        plan=tmp_path / "PLAN.md",
    ))
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        HELDOUT.main()
    assert not (output / "manifest.json").exists()


def completion_fixture(tmp_path: Path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = {
        "checkpoint": tmp_path / "checkpoint.pt",
        "selection": tmp_path / "selection.json",
        "development_score": tmp_path / "score.json",
        "completion_audit": tmp_path / "audit.json",
        "child_done": tmp_path / "child-done.json",
        "child_exit": tmp_path / "child-exit.json",
        "parent_done": tmp_path / "parent-done.json",
        "parent_exit": tmp_path / "parent-exit.json",
        "supervisor_exit": tmp_path / "supervisor-exit.json",
        "process_release": tmp_path / "process-release.json",
        "plan": tmp_path / "PLAN.md",
    }
    paths["checkpoint"].write_bytes(b"checkpoint")
    paths["selection"].write_text(json.dumps({
        "step": 256, "sha256": HELDOUT.SELECTED_CHECKPOINT_SHA256,
        "frozen_before_controls": True,
    }))
    paths["development_score"].write_text(json.dumps({
        "development_count_gates_passed": True,
        "gates": {"a": True, "b": True},
        "development_questions": 1024, "development_documents": 128,
        "independent_factual_bases": 32,
        "measurement_groups": [f"m{index}" for index in range(14)],
    }))
    paths["completion_audit"].write_text(json.dumps({
        "verdict": "PASS_RECOVERY_EXECUTION_AND_DEVELOPMENT_SCORER_REPLAY",
        "fresh_heldout_eligible": True, "run_complete": True,
        "development_gates_passed": True, "combined": {"selected_step": 256},
    }))
    done = {"selected_step": 256, "training_performed": False,
            "reselection_performed": False, "total_scored_rows": 14336}
    for name in ("child_done", "parent_done"):
        paths[name].write_text(json.dumps(done))
    for name in ("child_exit", "parent_exit"):
        paths[name].write_text(json.dumps({"exit_code": 0, "status": "done"}))
    paths["supervisor_exit"].write_text(json.dumps({
        "exit_code": 0, "driver_exit_code": 0,
        "process_release": {"released": True, "owned_driver_returned": True,
                            "conflicts_after": []},
    }))
    paths["process_release"].write_text(json.dumps({
        "schema": "cross-family-recovery-process-release/v1", "exec_exit_code": 0,
        "owned_pids": [{"pid": 1, "absent": True}],
        "lifecycle": {"exit": {"exit_code": 0}},
        "supervisor_process_release": {"released": True, "owned_driver_returned": True,
                                       "conflicts_after": []},
        "canonical_lock": {"acquired_and_released_without_unlink": True},
    }))
    paths["plan"].write_text("plan")
    return paths


def test_completion_inputs_require_all_gates_and_clean_lifecycle(tmp_path):
    paths = completion_fixture(tmp_path)
    HELDOUT.validate_completion_inputs(paths)
    score = json.loads(paths["development_score"].read_text())
    score["gates"]["b"] = False
    paths["development_score"].write_text(json.dumps(score))
    with pytest.raises(ValueError, match="development gates"):
        HELDOUT.validate_completion_inputs(paths)
    paths = completion_fixture(tmp_path / "release")
    supervisor = json.loads(paths["supervisor_exit"].read_text())
    supervisor["process_release"]["released"] = False
    paths["supervisor_exit"].write_text(json.dumps(supervisor))
    with pytest.raises(ValueError, match="supervisor release"):
        HELDOUT.validate_completion_inputs(paths)


def test_required_exclusions_include_prior_heldout_and_diversity_splits(monkeypatch, tmp_path):
    required = [
        HELDOUT.CURRICULUM / f"heldout-v1/data-v{version}/heldout-cases.json"
        for version in (1, 2)
    ] + [HELDOUT.DIVERSITY / f"data-v1/{split}-cases.json" for split in ("train", "dev")]
    monkeypatch.setattr(HELDOUT.PREPARE, "discover_case_artifacts", lambda **_kwargs: [])
    monkeypatch.setattr(HELDOUT, "_protocol_bound_case_inputs", lambda: [])
    paths = HELDOUT.exclusion_paths()
    assert all(path.resolve() in paths for path in required)
