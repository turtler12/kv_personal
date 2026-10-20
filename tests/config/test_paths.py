"""kvt.paths: the two roots (env only), every relpath per SCHEMAS.md, segment checks, hot-only dirs."""

from __future__ import annotations

from pathlib import Path

import pytest

from kvt import paths as P


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    d, h = tmp_path / "durable", tmp_path / "hot"
    monkeypatch.setenv("KVT_DURABLE", str(d))
    monkeypatch.setenv("KVT_HOT", str(h))
    return d, h


def test_roots(roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    d, h = roots
    assert P.durable_root() == d and P.hot_root() == h and P.hot_only() == h / "_hot"
    assert P.hot("maps/p/k/map.safetensors") == h / "maps/p/k/map.safetensors"
    assert P.durable("maps/p/k") == d / "maps/p/k"
    monkeypatch.delenv("KVT_HOT")
    with pytest.raises(P.RootNotSet, match="KVT_HOT"):
        P.hot_root()
    monkeypatch.setenv("KVT_HOT", "relative/dir")
    with pytest.raises(P.RootNotSet, match="absolute"):
        P.hot_root()
    for bad in ("", "/abs", "a/../b", "a//b", "./a"):
        with pytest.raises(ValueError):
            P.durable(bad)


def test_relpaths() -> None:
    assert P.data_rel("generic-mix-v1") == "data/generic-mix-v1"
    assert P.data_manifest_rel("generic-mix-v1") == "data/generic-mix-v1/MANIFEST.json"
    assert P.policy_rel("qwen3-8b", "ak") == "policy/qwen3-8b/ak"
    assert P.answers_header_rel("qwen3-8b", "ak") == "policy/qwen3-8b/ak/header.json"
    assert P.answers_index_rel("qwen3-8b", "ak") == "policy/qwen3-8b/ak/index_map.json"
    assert P.answers_rows_rel("qwen3-8b", "ak") == "policy/qwen3-8b/ak/rows.jsonl"
    assert P.answers_raw_rel("qwen3-8b", "ak", "code-17~x3") == "policy/qwen3-8b/ak/_raw/code-17~x3.json"
    pair = "qwen3-1.7b__qwen3-8b"
    assert P.stats_moments_rel(pair, "sk") == f"stats/{pair}/sk/moments.safetensors"
    assert P.stats_record_rel(pair, "sk") == f"stats/{pair}/sk/record.json"
    assert P.map_file_rel(pair, "rk") == f"maps/{pair}/rk/map.safetensors"
    assert P.map_record_rel(pair, "rk") == f"maps/{pair}/rk/record.json"
    assert P.control_weights_rel(pair, "ck") == f"controls/{pair}/ck/weights.safetensors"
    assert P.control_record_rel(pair, "ck") == f"controls/{pair}/ck/record.json"
    assert P.result_rel("quality_think", f"mapped/{pair}", "rk") == f"results/quality_think/mapped/{pair}/rk.jsonl"
    assert P.result_rel("zebralogic", "native/qwen3-8b", "rk", shard=2) == \
        "results/zebralogic/native/qwen3-8b/rk.shard2.jsonl"
    assert P.scores_rel("deveval", f"control/{pair}", "rk", "deveval@v2-clean") == \
        f"results/deveval/control/{pair}/rk.scores/deveval@v2-clean.jsonl"
    assert P.resume_rel("jk") == "resume/jk"
    assert P.resume_slot_rel("jk", "stage2", "B") == "resume/jk/stage2/B"
    assert P.run_rel("pod-1020") == "runs/pod-1020"
    assert P.writer_rel() == "WRITER"   # one claim per durable tree (DECISIONS #3), not per pipeline
    assert P.run_events_rel("pod-1020") == "runs/pod-1020/events.jsonl"
    assert P.run_status_rel("pod-1020") == "runs/pod-1020/status.json"
    assert P.run_log_rel("pod-1020", "fit-0123456789abcdef", 1) == "runs/pod-1020/logs/fit-0123456789abcdef/1.log"
    assert P.run_plot_rel("pod-1020", "ladder", "screen") == "runs/pod-1020/plots/ladder-screen.png"
    assert P.run_plot_rel("pod-1020", "ladder", "full", "json") == "runs/pod-1020/plots/ladder-full.json"
    assert P.migration_rel() == "migration"


def test_bad_components() -> None:
    for call in (lambda: P.map_rel("a/b", "k"), lambda: P.map_rel("..", "k"), lambda: P.policy_rel("", "k"),
                 lambda: P.result_rel("e", "weird/x", "k"), lambda: P.result_rel("e", "native/a/b", "k"),
                 lambda: P.result_rel("e", "native/m", "k", shard=-1), lambda: P.scores_rel("e", "native/m", "k", "x"),
                 lambda: P.resume_slot_rel("j", "n", "C"), lambda: P.run_plot_rel("p", "x", "mid")):
        with pytest.raises(ValueError):
            call()


def test_hot_only(roots: tuple[Path, Path]) -> None:
    _, h = roots
    hh = h / "_hot"
    assert P.weights_cache("disk") == hh / "weights" and P.weights_cache("shm") == P.SHM_WEIGHTS
    assert P.teacher_path("qwen3-8b", "tk") == hh / "teacher/qwen3-8b/tk.safetensors"
    assert P.scorer_env_dir("bcb@v1") == hh / "scorer_envs/bcb@v1"
    assert P.ratelimit_paths("glm5.3-zai-fp8") == (hh / "ratelimit/glm5.3-zai-fp8.lock",
                                                   hh / "ratelimit/glm5.3-zai-fp8.next")
    assert {P.ledger_path(), P.push_ledger_path()} == {hh / "ledger.sqlite", hh / "push.sqlite"}
    assert all(p.is_relative_to(hh) for p in (P.venv_dir(), P.tokcache_dir(), P.captures_dir(), P.teacher_dir()))
    assert not P.pushable("_hot/ledger.sqlite") and P.pushable("maps/p/k/map.safetensors")
    assert not P.pushable("WRITER") and P.writer_path() == roots[0] / "WRITER"
    with pytest.raises(ValueError):
        P.weights_cache("nvme")  # type: ignore[arg-type]
    assert P.configs_dir() == P.repo_root() / "configs" and (P.repo_root() / "kvt" / "paths.py").is_file()
