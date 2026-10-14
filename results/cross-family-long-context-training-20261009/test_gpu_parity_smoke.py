from __future__ import annotations

from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path

import pytest
import torch

import gpu_parity_smoke as smoke


@pytest.fixture
def held_leases(tmp_path: Path):
    root, locks = tmp_path / "campaign", tmp_path / "locks"
    root.mkdir()
    locks.mkdir()
    with ExitStack() as stack:
        paths = [root / "campaign.lock", *(locks / f"onetriangle-gpu-{i}.lock" for i in range(8))]
        streams = [stack.enter_context(path.open("a+")) for path in paths]
        for stream in streams:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        environment = {
            "LONG_CONTEXT_CAMPAIGN_LOCK_FD": str(streams[0].fileno()),
            "LONG_CONTEXT_GPU_LOCK_FDS_JSON": json.dumps({str(i): streams[i + 1].fileno() for i in range(8)}),
        }
        yield root, locks, streams, environment


def test_real_tiny_qwen_full_objective_capture_cache_and_adamw_parity_cpu(monkeypatch) -> None:
    # This exercises Transformers cache mutation/masking and the original
    # full-mapper path.  It is explicitly not evidence of CUDA integration.
    from transformers import PreTrainedModel

    def no_checkpoint(*_args, **_kwargs):
        raise AssertionError("tiny smoke must not load any model checkpoint")

    monkeypatch.setattr(PreTrainedModel, "from_pretrained", no_checkpoint)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        source, target = smoke.tiny_models(cuda=False)
        result = smoke.run_checks(source, target, require_cuda=False)
    finally:
        torch.set_num_threads(threads)
    assert result["validation_passed"] is True
    assert result["cuda_sharding_verified"] is False
    assert result["capacity_64k_verified"] is False
    assert (result["contexts"], result["questions"], result["supervised_tokens"]) == (4, 32, 64)
    assert result["frozen_models_sha256_before"] == result["frozen_models_sha256_after"]
    assert result["frozen_model_gradients_absent"] is True
    assert result["frozen_mapper_state_unchanged"] is True
    assert result["rotary_buffer_dtype"] == "torch.float32"
    assert result["receiver_config"]["rope_scaling"]["factor"] == 2.0
    assert result["receiver_config"]["max_position_embeddings"] == 65536
    assert len(result["cache_checks"]) == 2
    assert all(row["source_sparse_no_dense_verified"] for row in result["capture_checks"])
    assert set(result["clipped_gradient_checks"]) == {"down", "up"}
    assert all(value["relative_l2_error"] < 1e-4 for value in result["clipped_gradient_checks"].values())
    assert all(value["relative_l2_error"] < 1e-3 for value in result["adamw_delta_checks"].values())


def test_questions_use_actual_production_answer_eos_packer() -> None:
    groups = smoke.question_groups()
    assert [len(group) for group in groups] == [8] * 4
    for group in groups:
        for question in group:
            assert question.labels.tolist() == [[-100, question.gold_token, 1]]
            assert question.input_ids[0, -1].item() == question.gold_token
            assert question.attention_mask.tolist() == [[1, 1, 1]]
            assert question.gold_token not in question.negative_tokens
            assert len(set(question.negative_tokens)) == 7


@pytest.mark.parametrize("kind", ["gradient", "update"])
def test_comparison_rejects_missing_small_gradient_or_update(kind: str) -> None:
    # The absolute tolerance alone would accept these; relative L2 must refuse.
    with pytest.raises(AssertionError, match="relative L2"):
        smoke.compare(torch.zeros(3), torch.full((3,), 1e-10), kind)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_comparison_refuses_nonfinite_values(bad: float) -> None:
    with pytest.raises(AssertionError, match="nonfinite"):
        smoke.compare(torch.tensor([bad]), torch.tensor([1.0]), "cache")


def test_sparse_capture_watchdog_restores_dense_reference_helper() -> None:
    plan = smoke.alignment_module.token_overlap_plan([(0, 1), (1, 2)], [(0, 2)], text_length=2)
    before = plan.to_dense()
    with smoke.forbid_dense_alignment():
        with pytest.raises(AssertionError, match="densified"):
            plan.to_dense()
    torch.testing.assert_close(plan.to_dense(), before, rtol=0, atol=0)


def test_inherited_leases_match_all_nine_inodes_and_remain_held(held_leases) -> None:
    root, locks, streams, environment = held_leases
    result = smoke.verify_leases(environment, root=root, lock_directory=locks)
    assert result["campaign"]["inode"] == os.fstat(streams[0].fileno()).st_ino
    assert set(result["gpus"]) == {str(i) for i in range(8)}
    for stream in streams:
        with Path(stream.name).open() as probe:
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_unlocked_inherited_fd_is_refused_without_acquiring_it(held_leases) -> None:
    root, locks, streams, environment = held_leases
    fcntl.flock(streams[4].fileno(), fcntl.LOCK_UN)
    with pytest.raises(ValueError, match="not held"):
        smoke.verify_leases(environment, root=root, lock_directory=locks)
    with Path(streams[4].name).open() as probe:
        fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_unrelated_open_fd_cannot_borrow_another_descriptor_lease(held_leases) -> None:
    root, locks, streams, environment = held_leases
    with Path(streams[1].name).open() as other:
        fds = json.loads(environment["LONG_CONTEXT_GPU_LOCK_FDS_JSON"])
        fds["0"] = other.fileno()
        environment["LONG_CONTEXT_GPU_LOCK_FDS_JSON"] = json.dumps(fds)
        with pytest.raises(BlockingIOError):
            smoke.verify_leases(environment, root=root, lock_directory=locks)


@pytest.mark.parametrize("mutation", ["missing", "boolean", "duplicate", "wrong_inode"])
def test_gpu_lease_contract_rejects_partial_or_misdirected_ownership(held_leases, mutation: str) -> None:
    root, locks, streams, environment = held_leases
    fds = json.loads(environment["LONG_CONTEXT_GPU_LOCK_FDS_JSON"])
    if mutation == "missing":
        del fds["7"]
    elif mutation == "boolean":
        fds["1"] = True
    elif mutation == "duplicate":
        fds["1"] = fds["0"]
    else:
        fds["0"], fds["1"] = fds["1"], fds["0"]
    environment["LONG_CONTEXT_GPU_LOCK_FDS_JSON"] = json.dumps(fds)
    with pytest.raises(ValueError):
        smoke.verify_leases(environment, root=root, lock_directory=locks)


def test_output_is_exclusive_and_canonical(tmp_path: Path) -> None:
    root = tmp_path / "campaign"
    root.mkdir()
    output = root / "tiny-v1"
    assert smoke.validate_output(output, root=root) == output
    assert not output.exists()
    output.mkdir()
    with pytest.raises(ValueError, match="new directory"):
        smoke.validate_output(output, root=root)
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError, match="canonical"):
        smoke.validate_output(alias / "tiny-v2", root=root)
    with pytest.raises(ValueError):
        smoke.validate_output(tmp_path / "outside", root=root)


def test_immutable_json_write_does_not_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "RESULT.json"
    smoke.write_new(output, {"value": 1})
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        smoke.write_new(output, {"value": 2})
    assert output.read_bytes() == original
    assert output.stat().st_mode & 0o222 == 0


@pytest.mark.parametrize("field,bad", [("torch", "2.8.0"), ("transformers", "4.57.2"), ("accelerate", "1.13.0")])
def test_runtime_contract_is_fixed(field: str, bad: str) -> None:
    versions = {"torch": "2.7.0+cu128", "transformers": "4.57.3", "accelerate": "1.14.0"}
    smoke.verify_versions(versions)
    versions[field] = bad
    with pytest.raises(ValueError, match="requires Torch"):
        smoke.verify_versions(versions)


def test_source_index_uses_exact_imported_bytes() -> None:
    index = smoke.source_index()
    assert set(index) == {"gpu_parity_smoke.py", "long_context_runtime.py", "streamed_mapper.py",
        "cross_family_alignment_fast.py", "cross_family_multigpu.py", "cross_family_prefill.py", "cross_family_training.py"}
    for value in index.values():
        assert value["sha256"] == hashlib.sha256(Path(value["path"]).read_bytes()).hexdigest()
