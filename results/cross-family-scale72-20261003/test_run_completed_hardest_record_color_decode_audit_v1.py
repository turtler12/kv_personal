from __future__ import annotations
import fcntl
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
import pytest

HERE = Path(__file__).resolve().parent


def load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


fixtures = load("test_run_completed_hardest_record_color_audits_v1")


def source_fixture(root: Path, monkeypatch: pytest.MonkeyPatch):
    completed = load("run_completed_hardest_record_color_audits_v1")
    decode = load("run_completed_hardest_record_color_decode_audit_v1")
    for name in ("EVALUATION_MANIFEST_SHA256", "CONFIG_SHA256", "TRAIN_DONE_SHA256"):
        monkeypatch.setattr(completed, name, "a" * 64)
    monkeypatch.setattr(
        completed,
        "CHECKPOINT_SHA256",
        {f"step-{step:05d}.pt": "b" * 64 for step in completed.STEPS},
    )
    directory = root / completed.AUDIT_SOURCE
    directory.mkdir()
    for name in completed.AUDIT_FILES:
        (directory / name).write_bytes((HERE / name).read_bytes())
    fixtures.write(
        directory / "deployment-manifest.json",
        {
            "version": completed.AUDIT_SOURCE,
            "files": {
                name: completed.digest(directory / name)
                for name in completed.AUDIT_FILES
            },
        },
    )
    monkeypatch.setattr(completed, "ROOT", root)
    monkeypatch.setattr(
        completed,
        "__file__",
        str(directory / "run_completed_hardest_record_color_audits_v1.py"),
    )
    monkeypatch.setattr(
        decode,
        "__file__",
        str(directory / "run_completed_hardest_record_color_decode_audit_v1.py"),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    original_helper = decode._audit_helper

    def bound_helper(root):
        loaded = original_helper(root)
        for name in (
            "EVALUATION_MANIFEST_SHA256",
            "CONFIG_SHA256",
            "TRAIN_DONE_SHA256",
            "CHECKPOINT_SHA256",
            "RECORD_ORDER_CONFIG_SHA256",
        ):
            setattr(loaded, name, getattr(completed, name))
        return loaded

    monkeypatch.setattr(decode, "_audit_helper", bound_helper)
    return (completed, decode)


def cpu_modules(monkeypatch, *, initialized=False):
    state = SimpleNamespace(initialized=initialized)
    state.is_initialized = lambda: state.initialized
    calls = []

    class Tokenizer:
        @staticmethod
        def from_pretrained(path, *, local_files_only):
            assert local_files_only is True
            calls.append(path)
            return fixtures.FakeTokenizer()

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=state))
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoTokenizer=Tokenizer)
    )
    return (calls, state)


def test_manifest_binds_both_cpu_runners_before_decode_import(tmp_path, monkeypatch):
    completed, decode = source_fixture(tmp_path, monkeypatch)
    binding = completed.verify_audit_source(tmp_path)
    assert set(binding["audit_source_sha256"]) == completed.AUDIT_FILES
    assert decode._audit_helper(tmp_path).verify_audit_source(tmp_path) == binding
    helper = Path(completed.__file__)
    helper.write_text("raise AssertionError('must not import tampered helper')\n")
    with pytest.raises(ValueError, match="audit source differs"):
        decode._audit_helper(tmp_path)
    with pytest.raises(ValueError, match="source file differs"):
        completed.verify_audit_source(tmp_path)


@pytest.mark.parametrize("runner", ["completed", "decode"])
def test_cpu_audit_failures_leave_permanent_attempt_evidence(
    tmp_path, monkeypatch, runner
):
    completed, decode = source_fixture(tmp_path, monkeypatch)
    fixtures.terminal_fixture(tmp_path, status="development_rejected", exit_code=2)
    prefix = (
        "completed-cpu-audits"
        if runner == "completed"
        else "generated-token-decode-audit"
    )
    invoke = (
        completed.main
        if runner == "completed"
        else lambda: decode.main(["--root", str(tmp_path)])
    )
    with pytest.raises(FileNotFoundError):
        invoke()
    directory = tmp_path / completed.EVALUATION / "audits-v1"
    reservation = directory / f"{prefix}-RESERVED.json"
    failure = directory / f"{prefix}-FAILED.json"
    assert reservation.is_file() and failure.is_file()
    original = failure.read_bytes()
    assert json.loads(original)["status"] == "failed"
    assert not (directory / f"{prefix}.json").exists()
    with pytest.raises(FileExistsError, match="already attempted"):
        invoke()
    assert failure.read_bytes() == original


@pytest.mark.parametrize("runner", ["completed", "decode"])
def test_cpu_runners_require_exclusive_campaign_lock(tmp_path, monkeypatch, runner):
    completed, decode = source_fixture(tmp_path, monkeypatch)
    invoke = (
        completed.main
        if runner == "completed"
        else lambda: decode.main(["--root", str(tmp_path)])
    )
    with (tmp_path / "h100-campaign.lock").open("a+") as other:
        fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            invoke()
    assert not (tmp_path / completed.EVALUATION / "audits-v1").exists()


@pytest.mark.parametrize("runner", ["completed", "decode"])
def test_nonterminal_evaluation_is_refused_before_attempt_or_tokenizer(
    tmp_path, monkeypatch, runner
):
    completed, decode = source_fixture(tmp_path, monkeypatch)
    fixtures.terminal_fixture(tmp_path, status="running", exit_code=0)
    calls, _ = cpu_modules(monkeypatch)
    invoke = (
        completed.main
        if runner == "completed"
        else lambda: decode.main(["--root", str(tmp_path)])
    )
    with pytest.raises(ValueError, match="not terminal"):
        invoke()
    assert calls == []
    assert not (tmp_path / completed.EVALUATION / "audits-v1").exists()


def test_decode_entrypoint_uses_only_local_tokenizer_and_binds_source_attempt(
    tmp_path, monkeypatch
):
    completed, decode = source_fixture(tmp_path, monkeypatch)
    fixtures.terminal_fixture(tmp_path, status="development_rejected", exit_code=2)
    fixtures.write(
        tmp_path / completed.TRAIN / "config.json", {"target": "frozen-target"}
    )
    calls, _ = cpu_modules(monkeypatch)

    def audit(root, tokenizer):
        assert root == tmp_path and isinstance(tokenizer, fixtures.FakeTokenizer)
        with (tmp_path / "h100-campaign.lock").open("a+") as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return {"validation_passed": True, "final_data_bytes_read": False}

    monkeypatch.setattr(decode, "audit_completed", audit)
    decode.main(["--root", str(tmp_path)])
    directory = tmp_path / completed.EVALUATION / "audits-v1"
    result = completed.read(directory / "generated-token-decode-audit.json")
    binding = completed.verify_audit_source(tmp_path)
    assert all((result[key] == val for key, val in binding.items()))
    assert result["attempt_reservation_sha256"] == completed.digest(
        directory / "generated-token-decode-audit-RESERVED.json"
    )
    assert calls == ["frozen-target"]
    with pytest.raises(FileExistsError):
        decode.main(["--root", str(tmp_path)])


def test_decode_refuses_noncanonical_output_and_initialized_cuda(tmp_path, monkeypatch):
    completed, decode = source_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="canonical"):
        decode.main(["--root", str(tmp_path), "--output", str(tmp_path / "other.json")])
    fixtures.terminal_fixture(tmp_path, status="development_rejected", exit_code=2)
    fixtures.write(
        tmp_path / completed.TRAIN / "config.json", {"target": "frozen-target"}
    )
    calls, _ = cpu_modules(monkeypatch, initialized=True)
    with pytest.raises(RuntimeError, match="initialized CUDA"):
        decode.main(["--root", str(tmp_path)])
    assert calls == []
    assert (
        tmp_path
        / completed.EVALUATION
        / "audits-v1/generated-token-decode-audit-FAILED.json"
    ).exists()


def complete_decode_fixture(root: Path, monkeypatch):
    completed, decode = source_fixture(root, monkeypatch)
    fixtures.terminal_fixture(root, status="development_rejected", exit_code=2)
    admission = completed.terminal_evaluation(root)
    evaluation = root / completed.EVALUATION
    development = evaluation / "development"
    rows, cases = fixtures.rows_fixture(development)
    rows.rename(development / "paired-rows.jsonl")
    cases.rename(development / "paired-cases.json")
    checkpoint_dir = root / completed.TRAIN / "train/checkpoints"
    checkpoint_dir.mkdir(parents=True)
    hashes, candidates = ({}, [])
    for step in completed.STEPS:
        path = checkpoint_dir / f"step-{step:05d}.pt"
        path.write_bytes(str(step).encode())
        hashes[path.name] = completed.digest(path)
        candidates.append(
            {
                "step": step,
                "checkpoint": str(path),
                "checkpoint_sha256": hashes[path.name],
            }
        )
        selector_rows = [
            {
                "case": f"selector-{index}",
                "arm": "mapped",
                "generated_ids": [1],
                "generated_tokens": [1],
                "gold_first_token_nll": step / 1000.0,
                "terminated": True,
                "target_forward_lengths": [10, 1],
                "first_result_cache_tokens": 10,
                "final_cache_tokens": 11,
                "answer": "blue",
                "gold": "blue",
                "counterfactual_gold": "red",
                "correct": True,
                "counterfactual_correct": False,
            }
            for index in range(512)
        ]
        (development / f"selection-step-{step:05d}.jsonl").write_text(
            "".join((json.dumps(row) + "\n" for row in selector_rows))
        )
        fixtures.write(
            development / f"selection-step-{step:05d}.summary.json", {"rows": 512}
        )
    selection = {**candidates[2], "candidates": candidates}
    fixtures.write(development / "selection.json", selection)
    fixtures.write(development / "REJECTED.json", {"selection": selection})
    terminal_path = root / f"{completed.EVALUATION}-development-supervisor.json"
    terminal = completed.read(terminal_path)
    terminal["development_rejection"] = {
        "selection_products_sha256": fixtures.selection_product_hashes(development)
    }
    fixtures.write(terminal_path, terminal)
    admission = completed.terminal_evaluation(root)
    actual_rows = decode.jsonl(development / "paired-rows.jsonl")
    for row in actual_rows:
        row["checkpoint_sha256"] = selection["checkpoint_sha256"]
    (development / "paired-rows.jsonl").write_text(
        "".join((json.dumps(row) + "\n" for row in actual_rows))
    )
    target = root / "target"
    target.mkdir()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        fixtures.write(target / name, {"file": name})
    fixtures.write(target / "generation_config.json", {"eos_token_id": [99, 100]})
    public = {
        "target": {
            "path": str(target),
            "files": [
                {"file": path.name, "sha256": completed.digest(path)}
                for path in target.iterdir()
            ],
        }
    }
    fixtures.write(root / "public-model-manifest.json", public)
    fixtures.write(root / "staging-DONE.json", {"models": public})
    train = root / completed.TRAIN
    fixtures.write(train / "config.json", {"target": str(target)})
    fixtures.write(train / "train/DONE.json", {"checkpoint_sha256": hashes})
    augmentation_validation = fixtures.preparation_fixture(root, completed)
    directory = evaluation / "audits-v1"
    fixtures.write(
        directory / "completed-cpu-audits-RESERVED.json", {"status": "reserved"}
    )
    binding = {
        **completed.verify_audit_source(root),
        "attempt_reservation_sha256": completed.digest(
            directory / "completed-cpu-audits-RESERVED.json"
        ),
        "record_order_augmentation_validation": augmentation_validation,
    }
    preparation = {"validation_passed": True, "cpu_only": True}
    tokenizer_audit = {
        **binding,
        "schema_version": "scale72-hardest-record-color-development-tokenizer-audit/v1",
        "validation_passed": True,
        "hardest_record_color_training_preparation": preparation,
        "paired_rows_sha256": completed.digest(development / "paired-rows.jsonl"),
        "cases_sha256": completed.digest(development / "paired-cases.json"),
    }
    fixtures.write(directory / "development-tokenizer-audit.json", tokenizer_audit)
    fixtures.write(
        directory / "checkpoint-hash-validation.json",
        {
            **binding,
            "validation_passed": True,
            "checkpoint_payloads_transferred": False,
            "train_done_sha256": completed.digest(train / "train/DONE.json"),
        },
    )
    fixtures.write(
        directory / "completed-cpu-audits.json",
        {
            **binding,
            "schema_version": "scale72-hardest-record-color-completed-cpu-audits/v1",
            "validation_passed": True,
            "cpu_only": True,
            "finite_frozen_checkpoint_state_verified": True,
            "final_completed": False,
            "final_supervisor_sha256": None,
            "final_data_bytes_read": False,
            "hardest_record_color_training_preparation": preparation,
            "development_supervisor_sha256": admission["development_receipt_sha256"],
            "development_exit_sha256": admission["development_exit_sha256"],
            "tokenizer_audit_sha256": completed.digest(
                directory / "development-tokenizer-audit.json"
            ),
            "checkpoint_hash_audit_sha256": completed.digest(
                directory / "checkpoint-hash-validation.json"
            ),
            "hardest_color_negatives_sha256": completed.digest(
                train / "prepare/hardest-color-negatives.json"
            ),
            "hardest_color_negative_audit_sha256": completed.digest(
                train / "prepare/hardest-color-negative-audit.json"
            ),
            **{
                key: augmentation_validation[key]
                for key in (
                    "record_order_augmentations_sha256",
                    "record_order_augmentation_audit_sha256",
                    "augmentation_policy_sha256",
                )
            },
        },
    )
    return (completed, decode, directory)


def test_completed_decode_rechecks_all_6400_rows_without_final_data(
    tmp_path, monkeypatch
):
    _, decode, _ = complete_decode_fixture(tmp_path, monkeypatch)

    class CountingTokenizer(fixtures.FakeTokenizer):
        count = 0

        def decode(self, ids, *, skip_special_tokens):
            self.count += 1
            return super().decode(ids, skip_special_tokens=skip_special_tokens)

    tokenizer = CountingTokenizer()
    result = decode.audit_completed(tmp_path, tokenizer)
    assert tokenizer.count == 6400
    assert result["selection_products"]["total_rows"] == 2560
    assert result["stages"]["development"]["rows"] == 3840
    assert set(result["stages"]) == {"development"}
    assert result["selection_products"][
        "terminal_selection_products_sha256"
    ] == fixtures.selection_product_hashes(tmp_path / decode.EVALUATION / "development")
    assert (
        "omits per-row experiment_stage and checkpoint_sha256"
        in result["selection_products"]["selector_provenance_caveat"]
    )
    assert result["final_data_bytes_read"] is False
    assert "cannot recover the omitted terminal ID" in result["eos_caveat"]
    assert not (tmp_path / "campaign-v13/data/final.json").exists()


@pytest.mark.parametrize(
    "mutation", ["source", "failed", "checkpoint_hash", "tensor_proof", "rows"]
)
def test_decode_refuses_changed_or_incomplete_cpu_evidence(
    tmp_path, monkeypatch, mutation
):
    completed, decode, directory = complete_decode_fixture(tmp_path, monkeypatch)
    path = directory / "completed-cpu-audits.json"
    record = completed.read(path)
    if mutation == "source":
        record["source_manifest_sha256"] = "0" * 64
    elif mutation == "failed":
        fixtures.write(directory / "completed-cpu-audits-FAILED.json", {"failed": True})
    elif mutation == "checkpoint_hash":
        record["checkpoint_hash_audit_sha256"] = "0" * 64
    elif mutation == "tensor_proof":
        record["finite_frozen_checkpoint_state_verified"] = False
    else:
        rows = tmp_path / completed.EVALUATION / "development/paired-rows.jsonl"
        rows.write_text(rows.read_text() + "{}\n")
    fixtures.write(path, record)
    with pytest.raises(ValueError, match="CPU audit"):
        decode.audit_completed(tmp_path, fixtures.FakeTokenizer())


@pytest.mark.parametrize("mutation", [None, "checkpoint_bytes", "tensor_validator"])
def test_completed_adapter_delegates_tensor_validation_and_rehashes_all_checkpoints(
    tmp_path, monkeypatch, mutation
):
    completed, _, directory = complete_decode_fixture(tmp_path, monkeypatch)
    for name in (
        "development-tokenizer-audit.json",
        "checkpoint-hash-validation.json",
        "completed-cpu-audits.json",
    ):
        (directory / name).unlink()
    train = tmp_path / completed.TRAIN
    config = completed.read(train / "config.json")
    fixtures.write(
        tmp_path / f"{completed.TRAIN}-supervisor.json",
        {"status": "training_complete_evaluation_pending"},
    )
    fixtures.write(tmp_path / completed.EVALUATION / "provenance.json", {})
    done_sha = completed.digest(train / "train/DONE.json")
    recorded = {"train_done_sha256": done_sha, "candidate": completed.TRAIN}
    current = {
        "evaluation_source_manifest_sha256": completed.EVALUATION_MANIFEST_SHA256,
        "training_source_manifest_sha256": completed.TRAINING_MANIFEST_SHA256,
        "production_source_manifest_sha256": completed.PRODUCTION_MANIFEST_SHA256,
        "evaluator_sha256": "d" * 64,
        "returned_provenance": {"train_done_sha256": done_sha},
        "completed_training": recorded,
        "training_preparation": {"validation_passed": True},
    }
    supervisor = tmp_path / f"{completed.EVALUATION}-development-supervisor.json"
    receipt = completed.read(supervisor)
    receipt.update(
        {
            key: current[key]
            for key in (
                "evaluation_source_manifest_sha256",
                "training_source_manifest_sha256",
                "production_source_manifest_sha256",
                "evaluator_sha256",
            )
        },
        verified_training=recorded,
    )
    fixtures.write(supervisor, receipt)
    calls, _ = cpu_modules(monkeypatch)
    validator_calls = []

    def validate(root):
        assert root == tmp_path
        validator_calls.append("complete frozen tensor-state validator")
        if mutation == "tensor_validator":
            raise ValueError("finite frozen checkpoint state differs")
        return current

    monkeypatch.setattr(completed, "verify_training_with_evaluator", validate)
    monkeypatch.setattr(
        completed,
        "tokenizer_audit",
        lambda *_args: {
            "schema_version": "scale72-hardest-record-color-development-tokenizer-audit/v1",
            "validation_passed": True,
            "inherited_token_geometry_policy": {
                "actual_source_geometry_recomputed": True
            },
        },
    )
    if mutation == "checkpoint_bytes":
        (train / "train/checkpoints/step-00096.pt").write_bytes(
            b"changed checkpoint payload"
        )
    admission = completed.terminal_evaluation(tmp_path)
    binding = completed.verify_audit_source(tmp_path)
    reservation = directory / "completed-cpu-audits-RESERVED.json"
    if mutation:
        with pytest.raises(ValueError, match="checkpoint"):
            completed.run_completed_audits(tmp_path, admission, binding, reservation)
        assert not (directory / "completed-cpu-audits.json").exists()
    else:
        result = completed.run_completed_audits(
            tmp_path, admission, binding, reservation
        )
        hashed = completed.read(directory / "checkpoint-hash-validation.json")
        assert hashed["checkpoint_count"] == 5
        assert {row["file"] for row in hashed["checkpoints"]} == {
            f"step-{step:05d}.pt" for step in completed.STEPS
        }
        assert hashed["checkpoint_payloads_transferred"] is False
        assert result["finite_frozen_checkpoint_state_verified"] is True
        assert result["checkpoint_or_tensor_payloads_transferred"] is False
        assert (
            result["final_completed"] is False
            and result["final_data_bytes_read"] is False
        )
        assert result["attempt_reservation_sha256"] == completed.digest(reservation)
    assert calls == ["frozen-source", config["target"]]
    assert validator_calls == ["complete frozen tensor-state validator"]


@pytest.mark.parametrize(
    "mutation",
    [
        None,
        "swap_rows",
        "summary",
        "candidate_checkpoint",
        "missing_step",
        "contradictory_stage",
        "contradictory_checkpoint",
        "consistent_optional_fields",
    ],
)
def test_selector_binding_uses_terminal_product_hashes_with_actual_missing_row_provenance(
    tmp_path, monkeypatch, mutation
):
    completed, decode, _ = complete_decode_fixture(tmp_path, monkeypatch)
    development = tmp_path / completed.EVALUATION / "development"
    selection = completed.read(development / "selection.json")
    terminal_products = fixtures.selection_product_hashes(development)
    checkpoint_dir = tmp_path / completed.TRAIN / "train/checkpoints"
    checkpoint_hashes = completed.read(tmp_path / completed.TRAIN / "train/DONE.json")[
        "checkpoint_sha256"
    ]
    first = development / "selection-step-00000.jsonl"
    rows = decode.jsonl(first)
    assert "experiment_stage" not in rows[0] and "checkpoint_sha256" not in rows[0]
    if mutation == "swap_rows":
        second = development / "selection-step-00032.jsonl"
        first_bytes, second_bytes = (first.read_bytes(), second.read_bytes())
        first.write_bytes(second_bytes)
        second.write_bytes(first_bytes)
    elif mutation == "summary":
        fixtures.write(development / "selection-step-00000.summary.json", {"rows": 511})
    elif mutation == "candidate_checkpoint":
        selection["candidates"][0]["checkpoint"] = selection["candidates"][1][
            "checkpoint"
        ]
        selection["candidates"][0]["checkpoint_sha256"] = selection["candidates"][1][
            "checkpoint_sha256"
        ]
    elif mutation == "missing_step":
        terminal_products.pop("32")
    elif mutation in (
        "contradictory_stage",
        "contradictory_checkpoint",
        "consistent_optional_fields",
    ):
        if mutation == "contradictory_stage":
            rows[0]["experiment_stage"] = "fresh_final"
        elif mutation == "contradictory_checkpoint":
            rows[0]["checkpoint_sha256"] = "f" * 64
        else:
            rows[0]["experiment_stage"] = "development"
            rows[0]["checkpoint_sha256"] = selection["candidates"][0][
                "checkpoint_sha256"
            ]
        first.write_text("".join((json.dumps(row) + "\n" for row in rows)))
        terminal_products["0"]["rows"] = completed.digest(first)

    def check():
        return decode.audit_selection_products(
            fixtures.FakeTokenizer(),
            development=development,
            selection=selection,
            terminal_ids={99, 100},
            checkpoint_dir=checkpoint_dir,
            checkpoint_sha256=checkpoint_hashes,
            terminal_products=terminal_products,
        )

    if mutation not in (None, "consistent_optional_fields"):
        with pytest.raises(ValueError, match="selection"):
            check()
    else:
        result = check()
        assert result["total_rows"] == 2560
        assert result["terminal_selection_products_sha256"] == terminal_products
        assert "product-level provenance" in result["selector_provenance_caveat"]


class PairTokenizer:
    pad_token_id = 0

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return {
            "Question? ": [10, 11],
            "blue": [1],
            "red": [2],
            "Question? blue": [10, 11, 1],
            "Question? red": [10, 11, 2],
        }[text]


def real_packer_fixture(tmp_path, monkeypatch):
    completed = load("run_completed_hardest_record_color_audits_v1")
    production = tmp_path / "src-v10"
    relative = Path(
        "research/router/research/real_kv_transfer/cross_family_training.py"
    )
    source = HERE.parents[1] / relative
    destination = production / relative
    destination.parent.mkdir(parents=True)
    destination.write_bytes(source.read_bytes())
    fixtures.write(
        production / "deployment-manifest.json",
        {"version": "src-v10", "files": {str(relative): completed.digest(destination)}},
    )
    monkeypatch.setattr(
        completed,
        "PRODUCTION_MANIFEST_SHA256",
        completed.digest(production / "deployment-manifest.json"),
    )
    packer, packer_sha = completed.production_teacher_forcing_packer(tmp_path)
    assert packer_sha == completed.digest(source)
    return (completed, packer)


@pytest.mark.parametrize(
    "mutation",
    [None, "wrong_boundary", "eos", "wrong_answer", "position", "input", "mask"],
)
def test_exact_production_packer_checks_both_answer_eos_pairs(
    tmp_path, monkeypatch, mutation
):
    completed, packer = real_packer_fixture(tmp_path, monkeypatch)
    tokenizer = PairTokenizer()
    case = {"suffix": "Question? ", "answer": "blue", "wrong_answer": "red"}
    if mutation == "wrong_boundary":
        original_encode = tokenizer.encode

        def crossed(text, *, add_special_tokens):
            return (
                [10, 12, 2]
                if text == "Question? red"
                else original_encode(text, add_special_tokens=add_special_tokens)
            )

        monkeypatch.setattr(tokenizer, "encode", crossed)
    real_packer = packer

    def changed(*args):
        packed = real_packer(*args)
        if mutation == "eos":
            packed["labels"][1, -1] = 98
        elif mutation == "wrong_answer":
            packed["labels"][1, -2] = 1
        elif mutation == "position":
            packed["labels"][0, 0] = 1
        elif mutation == "input":
            packed["input_ids"][1, -1] = 1
        elif mutation == "mask":
            packed["attention_mask"][1, -1] = 0
        return packed

    if mutation:
        with pytest.raises(ValueError, match="teacher-forcing"):
            completed.verify_teacher_forcing_pair(
                changed, tokenizer, case, [10, 11], [1], [2], 99
            )
    else:
        completed.verify_teacher_forcing_pair(
            changed, tokenizer, case, [10, 11], [1], [2], 99
        )
