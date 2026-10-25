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
    pair = "qwen3-1.7b__qwen3-8b"
    assert P.stats_moments_rel(pair, "sk") == f"stats/{pair}/sk/moments.safetensors"
    assert P.stats_record_rel(pair, "sk") == f"stats/{pair}/sk/record.json"
    assert P.map_file_rel(pair, "rk") == f"maps/{pair}/rk/map.safetensors"
    assert P.map_record_rel(pair, "rk") == f"maps/{pair}/rk/record.json"
    assert P.control_weights_rel(pair, "ck") == f"controls/{pair}/ck/weights.safetensors"
    assert P.control_record_rel(pair, "ck") == f"controls/{pair}/ck/record.json"
    assert P.result_rel("quality@on", f"mapped/{pair}", "rk") == f"results/quality@on/mapped/{pair}/rk.jsonl"
    assert P.result_rel("zebralogic", "native/qwen3-8b", "rk", shard=2) == \
        "results/zebralogic/native/qwen3-8b/rk.shard2.jsonl"
    assert P.scores_rel("deveval", f"control/{pair}", "rk", "deveval@v2-clean") == \
        f"results/deveval/control/{pair}/rk.scores/deveval@v2-clean.jsonl"
    assert P.resume_rel("rk", "jk") == "resume/rk/jk"             # grouped by owner key (ext A1 #14)
    assert P.resume_slot_rel("rk", "jk", "stage2", "B") == "resume/rk/jk/stage2/B"
    assert P.legacy_map_rel(pair, "rc-f6d4a0544319") == f"maps/legacy/{pair}/rc-f6d4a0544319"   # DECISIONS #35
    assert P.legacy_map_file_rel(pair, "rc-f6d4a0544319").endswith("/map.safetensors")
    assert P.legacy_map_record_rel(pair, "rc-f6d4a0544319").endswith("/record.json")
    assert P.legacy_map_notes_rel(pair, "rc-f6d4a0544319").endswith("/LEGACY.md")
    assert P.run_rel("pod-1020") == "runs/pod-1020"
    assert P.writer_rel("pod-1020") == "WRITERS/pod-1020.json"   # one pod claim per pipeline
    assert P.run_events_rel("pod-1020", "pod-a") == "runs/pod-1020/events.pod-a.jsonl"    # per pod
    assert P.run_plan_rel("pod-1020") == "runs/pod-1020/plan.json"
    assert P.run_status_rel("pod-1020") == "runs/pod-1020/status.json"
    assert P.run_log_rel("pod-1020", "fit/qwen3-1.7b__qwen3-8b/sup1k", "pod-a", 1) == \
        "runs/pod-1020/logs/fit/qwen3-1.7b__qwen3-8b/sup1k/pod-a-1.log"                       # logical step ids
    assert P.run_plot_rel("pod-1020", "ladder", "screen") == "runs/pod-1020/plots/ladder-screen.png"
    assert P.run_plot_rel("pod-1020", "ladder", "full", "json") == "runs/pod-1020/plots/ladder-full.json"
    assert P.migration_rel() == "migration"


def test_bad_components() -> None:
    for call in (lambda: P.map_rel("a/b", "k"), lambda: P.map_rel("..", "k"), lambda: P.policy_rel("", "k"),
                 lambda: P.result_rel("e", "weird/x", "k"), lambda: P.result_rel("e", "native/a/b", "k"),
                 lambda: P.result_rel("e", "native/m", "k", shard=-1), lambda: P.scores_rel("e", "native/m", "k", "x"),
                 lambda: P.resume_slot_rel("o", "j", "n", "C"), lambda: P.run_plot_rel("p", "x", "mid"),
                 lambda: P.map_rel("legacy", "k"), lambda: P.legacy_map_rel("p", "0123"),
                 lambda: P.run_log_rel("p", "eval/../x", "pod", 0), lambda: P.run_events_rel("p", "a/b")):
        with pytest.raises(ValueError):
            call()


def test_hot_only(roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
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
    assert not P.pushable("WRITERS/p.json") and P.writer_path("p") == roots[0] / "WRITERS/p.json"
    # stage-1 moments (final file + mid-pass resume slots) are hot-only unless globals [runner] push_stats
    moments, slot = P.stats_moments_rel("p", "k"), "resume/k/j/moments/A/tensors.safetensors"
    assert not P.pushable(moments) and not P.pushable(slot) and not P.pushable("resume/k/j/moments/B/SLOT.json")
    assert P.pushable(moments, stats=True) and P.pushable(slot, stats=True)
    assert P.pushable(P.stats_record_rel("p", "k")) and P.pushable("resume/k/j/stage2/A/SLOT.json")
    assert not P.pushable("policy/r/ak/_raw/x.json") and not P.pushable("migration/x") and not P.pushable("stats/p/k/x")
    assert P.push_lock_path() == hh / "push.lock"
    assert P.restore_displaced_dir() == hh / "restore_displaced" and P.setup_log_dir() == hh / "setup"
    assert P.runner_log_path() == hh / "runner.log"
    with pytest.raises(ValueError):
        P.weights_cache("nvme")  # type: ignore[arg-type]
    assert P.configs_dir() == P.repo_root() / "configs" and (P.repo_root() / "kvt" / "paths.py").is_file()
    monkeypatch.setenv(P.ENV_CONFIGS, str(tmp_path / "snap"))
    assert P.configs_dir() == tmp_path / "snap"


def test_pod_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """``$KVT_POD`` names the pod (per-pod runner files), else ``$RUNPOD_POD_ID``, else the host name."""
    monkeypatch.setenv("KVT_POD", "pod-7")
    monkeypatch.setenv("RUNPOD_POD_ID", "rp-1")
    assert P.pod_id() == "pod-7"
    monkeypatch.delenv("KVT_POD")
    assert P.pod_id() == "rp-1"
    monkeypatch.delenv("RUNPOD_POD_ID")
    import socket
    assert P.pod_id() == socket.gethostname()


def test_token_tables_are_durable_and_adopt_the_old_hot_copy(roots: tuple[Path, Path]) -> None:
    assert P.pushable("tokcache/lengths-ruler@off-0123456789abcdef.json")
    assert not P.pushable("tokcache/docset-k.npz") and not P.pushable("tokcache/x/y.json")
    old = P.tokcache_dir() / "lengths-e-k.json"
    old.parent.mkdir(parents=True)
    old.write_text('{"i0": [1, 2, 3]}')
    assert P.token_table("lengths-e-k.json") == roots[1] / "tokcache" / "lengths-e-k.json"
    assert P.token_table("lengths-e-k.json").read_text() == old.read_text()
