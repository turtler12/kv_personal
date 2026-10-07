"""Deterministic CPU geometry, exclusion and immutable preparation tests."""
from __future__ import annotations

import ast
import copy
import fcntl
import hashlib
import importlib.util
import json
import random
import re
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("tested_context_preparation", HERE / "prepare_context_extension_v1.py")
assert SPEC is not None and SPEC.loader is not None
prep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prep)


class Tokenizer:
    """Concatenative CPU fixture; all color words are individual tokens."""

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        return [int(hashlib.sha256(word.encode()).hexdigest()[:8], 16)
                for word in re.findall(r"\w+|[^\w\s]", text)]

    def apply_chat_template(self, messages: list[dict[str, str]], *, tokenize: bool,
                            add_generation_prompt: bool, **_kwargs: Any) -> str:
        assert not tokenize
        return "".join(message["content"] + "\n<end>\n" for message in messages) + (
            "<assistant>\n" if add_generation_prompt else "")


def frozen_generator() -> Any:
    """Execute unchanged pure production functions without importing model classes."""
    repository = HERE.parents[1]
    folder = repository / "research/router/research/real_kv_transfer"
    scope: dict[str, Any] = {"Any": Any, "Collection": Any, "random": random,
                             "hashlib": hashlib, "json": json, "re": re}
    functions = {
        "cross_family_training.py": {"enumerate_training_questions"},
        "cross_family_prefill.py": {"make_cases"},
        "cross_family_scale_data.py": {"identity", "token_hash", "add_filler", "expand_questions",
                                       "generate_splits", "validate_splits"},
    }
    constants = {"COLORS", "NAMES", "FACT", "FILLER", "SYSTEM_PROMPT", "_FACT_PATTERN", "_QUESTION_PATTERN"}
    for filename, names in functions.items():
        tree = ast.parse((folder / filename).read_text())
        body: list[ast.stmt] = [node for node in tree.body if
                (isinstance(node, ast.FunctionDef) and node.name in names)
                or (isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                    and target.id in constants for target in node.targets))]
        exec(compile(ast.Module(body=body, type_ignores=[]), filename, "exec"), scope)
    return SimpleNamespace(**scope)


def simple_base(index: int) -> dict[str, Any]:
    prefix = "\n".join(f"The name{index}x{slot} box is {'red' if slot % 2 == 0 else 'blue'}."
                       for slot in range(8)) + "\n"
    wrong = prefix.replace(f"name{index}x0 box is red", f"name{index}x0 box is blue").replace(
        f"name{index}x1 box is blue", f"name{index}x1 box is red")
    return {"id": f"case-{index}", "base_id": f"base-{index}", "prefix": prefix,
            "wrong_prefix": wrong, "suffix": f"What color is the name{index}x0 box?\n",
            "empty": f"What color is the name{index}x0 box?\n", "answer": "red", "wrong_answer": "blue",
            "original_identity": prep.identity(prefix), "wrong_identity": prep.identity(wrong), "records": 8}


def exclusion_fixture() -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    schedule = [{"update": index + 1, "base_id": f"base-{index}", "case": simple_base(index)}
                for index in range(512)]
    retained = {row["case"][key] for row in schedule[:128] for key in ("original_identity", "wrong_identity")}
    others = [prep.text_sha(f"old-{index}") for index in range(1172)]
    registry = sorted(retained | set(others))
    projection = [{"original_identity_sha256": others[index * 2],
                   "wrong_identity_sha256": others[index * 2 + 1]}
                  for _bucket in range(4) for index in range(64)]
    return registry, schedule, projection


def test_complete_exclusion_union_covers_retained_additions_and_consumed_final() -> None:
    registry, schedule, final = exclusion_fixture()
    before = copy.deepcopy((registry, schedule, final))
    union, audit = prep.exclusion_union(registry, schedule, final)
    assert len(union) == 2196 and union == sorted(set(union))
    assert audit["registry_training_overlap"] == 256
    assert audit["consumed_final_covered_by_registry"] is True
    assert audit["excluded_identities_sha256"] == prep.hash_json(union)
    assert (registry, schedule, final) == before


@pytest.mark.parametrize("mutation", ["registry_duplicate", "schedule_duplicate", "stored_identity", "retained_missing",
                                      "new_training_collision", "final_missing", "final_train_overlap", "bool_update"])
def test_exclusion_fail_closed(mutation: str) -> None:
    registry, schedule, final = exclusion_fixture()
    if mutation == "registry_duplicate":
        registry[0] = registry[1]
    elif mutation == "schedule_duplicate":
        schedule[1]["case"] = schedule[0]["case"]
    elif mutation == "stored_identity":
        schedule[0]["case"]["wrong_identity"] = "0" * 64
    elif mutation == "retained_missing":
        registry.remove(schedule[0]["case"]["original_identity"])
        registry.append("0" * 64)
        registry.sort()
    elif mutation == "new_training_collision":
        registry[0] = schedule[128]["case"]["original_identity"]
        registry.sort()
    elif mutation == "final_missing":
        final[0]["original_identity_sha256"] = "0" * 64
    elif mutation == "final_train_overlap":
        final[0]["original_identity_sha256"] = schedule[0]["case"]["original_identity"]
    else:
        schedule[0]["update"] = True
    with pytest.raises(ValueError):
        prep.exclusion_union(registry, schedule, final)


def test_balanced_question_derivation_preserves_nonfact_bytes_and_changes_answer() -> None:
    base = simple_base(2)
    for index in range(8):
        selected = prep.select_question(base, index)
        assert selected["answer"] != selected["wrong_answer"]
        assert selected["question_index"] == index
        assert f"name2x{index}" in selected["suffix"] and f"name2x{index}" in selected["empty"]
        assert prep.FACT.sub("<fact>", selected["wrong_prefix"]) == prep.FACT.sub("<fact>", base["prefix"])
        assert selected["prefix"] == base["prefix"]
        assert sorted(color for _, color in prep.FACT.findall(selected["wrong_prefix"])) == sorted(
            color for _, color in prep.FACT.findall(base["prefix"]))


def test_actual_32k_total_budget_never_uses_overshooting_prefix_builder() -> None:
    tokenizer, data = Tokenizer(), frozen_generator()
    base = prep.select_question(simple_base(0), 7)
    case = prep.extend_case(base, 32768, 2, "measured", tokenizer, tokenizer, data.add_filler)
    total = case["target_prefix_tokens"] + case["suffix_tokens"] + 8
    assert total <= 32768 < total + case["next_padding_unit_tokens"]
    assert 0 <= case["unused_budget_tokens"] < case["next_padding_unit_tokens"]
    assert case["source_tokens"] == case["wrong_source_tokens"]
    assert case["original_identity"] == base["original_identity"]
    assert prep.token_hash(tokenizer.encode(case["prefix"])) == case["target_token_hash"]


@pytest.mark.parametrize("fault", ["wrong_geometry", "suffix_boundary", "answer_boundary", "source_capacity",
                                   "answer_collision", "fact_mutation", "no_upper_bound"])
def test_extension_geometry_failure_is_terminal(fault: str) -> None:
    target, source, data = Tokenizer(), Tokenizer(), frozen_generator()
    base = prep.select_question(simple_base(0), 0)
    original = target.encode
    if fault == "wrong_geometry":
        target.encode = lambda text, **kw: original(text, **kw) + ([1] if "name0x0 box is blue" in text else [])
    elif fault == "suffix_boundary":
        target.encode = lambda text, **kw: original(text, **kw) + ([1] if "The" in text and "What" in text else [])
    elif fault == "answer_boundary":
        target.encode = lambda text, **kw: original(text, **kw) + ([1] if "What" in text and text.endswith("red") else [])
    elif fault == "source_capacity":
        source.encode = lambda text, **_kw: [1] * 131073
    elif fault == "answer_collision":
        target.encode = lambda text, **kw: [42] if text in {"red", "blue"} else original(text, **kw)
    elif fault == "fact_mutation":
        filler = data.add_filler
        data.add_filler = lambda text, n, pos: filler(text, n, pos).replace("name0x0", "changed")
    else:
        data.add_filler = lambda text, _n, _pos: text
    with pytest.raises(ValueError):
        prep.extend_case(base, 8192, 0, "measured", source, target, data.add_filler)


def test_frozen_generator_full_product_repeatability_and_safe_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prep, "BUCKETS", (256, 512, 1024))
    data, tokenizer = frozen_generator(), Tokenizer()
    rng = random.getstate()
    cases, proof = prep.generate_cases(data, tokenizer, tokenizer, ["f" * 64])
    repeated, second = prep.generate_cases(data, tokenizer, tokenizer, ["f" * 64])
    assert cases == repeated and proof == second and random.getstate() == rng
    assert {key: len(value) for key, value in cases.items()} == {"smoke": 3, "measured": 192}
    assert len({case["base_id"] for case in cases["measured"]}) == 64
    for index in range(64):
        group = [cases["measured"][index + offset * 64] for offset in range(3)]
        assert len({case["suffix"] for case in group}) == len({case["original_identity"] for case in group}) == 1
        assert {case["question_index"] for case in group} == {index % 8}
        assert {case["filler_placement"] for case in group} == {index % 3}
        assert all(case["answer"] != case["wrong_answer"] for case in group)
    forbidden = {"prefix", "wrong_prefix", "suffix", "empty", "answer", "wrong_answer", "base_id", "generated_ids"}
    assert all(not (set(row) & forbidden) for row in proof["case_projection"])
    assert proof["case_projection_sha256"] == prep.hash_json(proof["case_projection"])
    assert proof["measured_filler_placement_counts_per_bucket"] == {"0": 22, "1": 21, "2": 21}
    assert proof["measured_question_index_counts_per_bucket"] == {str(i): 8 for i in range(8)}


def test_postselection_identity_collision_does_not_retry_generator(monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer, actual = Tokenizer(), frozen_generator()
    bases = actual.generate_splits(tokenizer, tokenizer, seed=prep.SEED, train_count=0, dev_count=0,
                                   test_count=64, warmup_count=1, buckets=(128,), excluded_identities=[])
    excluded = prep.select_question(bases["test"][0], 0)["wrong_identity"]
    calls: list[dict[str, Any]] = []

    def generator(*_args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return bases

    data = SimpleNamespace(generate_splits=generator, add_filler=actual.add_filler)
    with pytest.raises(ValueError, match="fresh identity collision"):
        prep.generate_cases(data, tokenizer, tokenizer, [excluded])
    assert len(calls) == 1 and calls[0]["seed"] == 202610067


def test_fixed_protocol_and_frozen_local_metadata_pins() -> None:
    assert prep.SEED == 202610067 and prep.BUCKETS == (8192, 16384, 32768) and prep.MAX_NEW_TOKENS == 8
    evidence = HERE / "remote-evidence"
    private = {"training-identity-registry-v1/registry.json", "expanded-facts-v1/prepare/schedule.json"}
    for relative, digest in prep.INPUT_SHA256.items():
        if relative in private:
            continue
        path = HERE / "deployment-manifest-v10.json" if relative == "src-v10/deployment-manifest.json" else evidence / relative
        assert prep.sha(path) == digest
    assert not any(relative.endswith("/data/final.json") for relative in prep.INPUT_SHA256)


def test_unresolved_source_manifest_refuses_before_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CONTEXT_EXTENSION_MANIFEST_SHA256", raising=False)
    with pytest.raises(ValueError, match="unresolved"):
        prep.verify_sources(tmp_path)


def test_hash_mismatch_refuses_before_private_data_parse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prep, "INPUT_SHA256", {"metadata.json": "0" * 64})
    (tmp_path / "metadata.json").write_text("{}")
    with pytest.raises(ValueError, match="pinned input"):
        prep.verify_inputs(tmp_path)


def test_same_inode_unheld_lock_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock_path = tmp_path / "h100-campaign.lock"
    lock_path.touch()
    real_sha = prep.sha
    monkeypatch.setattr(prep, "ROOT", tmp_path)
    monkeypatch.setattr(prep.sys, "executable", str(tmp_path / "runtime-v2/bin/python"))
    monkeypatch.setattr(prep, "sha", lambda path: prep.MACHINE_SHA256 if path == Path("/etc/machine-id") else real_sha(path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    with lock_path.open("a+") as lock:
        monkeypatch.setenv(prep.LOCK_ENV, str(lock.fileno()))
        with pytest.raises(ValueError, match="not held"):
            prep.verify_host(tmp_path)
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert prep.verify_host(tmp_path) == lock.fileno()


@pytest.fixture
def prepare_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    output = tmp_path / "context-extension-v1/prepare"
    output.parent.mkdir()
    monkeypatch.setattr(prep, "BUCKETS", (256, 512, 1024))
    monkeypatch.setattr(prep, "verify_host", lambda _root: 0)
    monkeypatch.setattr(prep, "verify_sources", lambda _root: "a" * 64)
    monkeypatch.setattr(prep, "verify_inputs", lambda _root: {"frozen-metadata.json": "b" * 64})
    monkeypatch.setattr(prep, "load_exclusions", lambda _root: (["f" * 64], {"excluded_identities": 1}, {}))
    monkeypatch.setattr(prep, "production", lambda _root: frozen_generator())
    monkeypatch.setattr(prep, "load_tokenizers", lambda _root, _config: (Tokenizer(), Tokenizer(), {}))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False)))
    return output


def test_once_only_output_hashes_privacy_and_complete_manifest(prepare_fixture: Path) -> None:
    output = prepare_fixture
    done = prep.prepare(output.parents[1], output)
    assert set(p.name for p in output.iterdir()) == {
        "smoke-cases.json", "measured-cases.json", "generation-audit.json", "RESERVED.json", "DONE.json"}
    assert set(done["files"]) == {"smoke-cases.json", "measured-cases.json", "generation-audit.json"}
    assert all(prep.sha(output / name) == digest for name, digest in done["files"].items())
    assert len(prep.read(output / "measured-cases.json")) == 192
    assert "case_projection" not in done and '"prefix":' not in json.dumps(done)
    assert done["old_final_data_bytes_read"] is False and done["private_cases_exported"] is False
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    with pytest.raises(ValueError, match="already attempted"):
        prep.prepare(output.parents[1], output)
    assert before == {path.name: path.read_bytes() for path in output.iterdir()}


def test_failure_preserves_reservation_and_never_leaks_error_text(prepare_fixture: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: Any) -> Any:
        raise RuntimeError("private secret prefix data")

    monkeypatch.setattr(prep, "generate_cases", refuse)
    output = prepare_fixture
    with pytest.raises(RuntimeError):
        prep.prepare(output.parents[1], output)
    assert set(path.name for path in output.iterdir()) == {"RESERVED.json", "FAILED.json"}
    failed = prep.read(output / "FAILED.json")
    assert failed["error_sha256"] == prep.text_sha("private secret prefix data")
    assert "private secret" not in json.dumps(failed)
    with pytest.raises(ValueError, match="already attempted"):
        prep.prepare(output.parents[1], output)


def test_prior_outcome_stage_refuses_before_dataset_reservation(prepare_fixture: Path) -> None:
    (prepare_fixture.parent / "measured").mkdir()
    with pytest.raises(ValueError, match="outcome stage exists"):
        prep.prepare(prepare_fixture.parents[1], prepare_fixture)
    assert not prepare_fixture.exists()
