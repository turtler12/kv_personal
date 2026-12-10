from pathlib import Path

import pytest

from scripts.inkling_confirmation_run import read, save, sha
from scripts.inkling_fixed_tail_chart import chunks, docker, finalize, preflight


def test_chunks_preserve_every_question_and_reject_truncation():
    jobs = [dict(uid=str(i), prefix_length=n) for i, n in enumerate([3, 7, 4, 4, 8])]
    result = list(chunks(jobs, 10))
    assert [j for group in result for j in group] == jobs
    assert [sum(j["prefix_length"] for j in group) for group in result] == [10, 8, 8]
    with pytest.raises(ValueError, match="one prefix"):
        list(chunks(jobs, 6))


def test_chunks_never_split_native_batches():
    jobs = [dict(uid=str(i), prefix_length=1) for i in range(20)]
    groups = list(chunks(jobs, 12, batch_width=8))
    assert [len(group) for group in groups] == [8, 12]
    assert [j for group in groups for j in group] == jobs
    with pytest.raises(ValueError, match="native batch"):
        list(chunks(jobs, 7, batch_width=8))


def prepared(root):
    save(root / "checkpoint/index.json", {"complete": True})
    save(root / "plan.json", {"frozen": True})
    config = dict(checkpoint=str(root / "checkpoint"), code=str(root), scratch_gib=2, reserve_gib=0, tail=64)
    save(root / "config.json", config)
    save(
        root / "prepared.json",
        dict(
            files={"plan.json": sha(root / "plan.json")},
            code_pins={},
            checkpoint_pins={"checkpoint": sha(root / "checkpoint/index.json")},
            chunks=[dict(prefix_tokens=10, n=1)],
            tasks={"ruler": dict(n=1)},
        ),
    )
    return config


def test_preflight_rejects_changed_prompt_and_insufficient_budget(tmp_path):
    config = prepared(tmp_path)
    assert preflight(tmp_path, config)["questions"] == 1
    with pytest.raises(ValueError, match="scratch budget"):
        preflight(tmp_path, dict(config, scratch_gib=0))
    save(tmp_path / "plan.json", {"frozen": False})
    with pytest.raises(ValueError, match="frozen run input changed"):
        preflight(tmp_path, config)


def test_prepare_container_has_no_gpu_until_explicitly_selected(tmp_path):
    args = docker({"code": str(tmp_path)}, tmp_path, ["-m", "scripts.inkling_fixed_tail_chart", "internal-prepare"])
    assert "--gpus" not in args
    gpu_args = docker({"code": str(tmp_path)}, tmp_path, ["-m", "kvt_vllm.inkling_pilot"], "all")
    assert "--gpus" in gpu_args and "--user" not in gpu_args
    assert "--user" in args


def test_final_merge_rejects_different_winners_before_reading_outputs(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    prepared(a)
    prepared(b)
    for root in [a, b]:
        p = read(root / "prepared.json")
        p["chunks"] = []
        save(root / "prepared.json", p)
    save(b / "config.json", dict(read(b / "config.json"), tail=1024))
    with pytest.raises(ValueError, match="same mapper, tail"):
        finalize([a, b], Path(tmp_path / "output"))


def test_prepare_rejects_a_directory_as_engine_config_before_docker(tmp_path, monkeypatch):
    from scripts.inkling_fixed_tail_chart import main

    config = {key: str(tmp_path) for key in ("code", "native", "models", "checkpoint", "engine")}
    save(tmp_path / "index.json", {})
    config.update(index=str(tmp_path / "index.json"), tail=1024, chunk_tokens=1024, scratch_gib=1, reserve_gib=1)
    save(tmp_path / "config.json", config)
    out = tmp_path / "run"
    monkeypatch.setattr("sys.argv", ["chart", "prepare", "--root", str(out), "--config", str(tmp_path / "config.json")])
    with pytest.raises(ValueError, match="engine must reference a file"):
        main()
    assert not out.exists()
