"""``tp.lockstep_check`` on the CPU (gloo, spawned ranks): equal inputs pass, a differing value or call site raises
:class:`LockstepError` on every rank naming the ranks that differ; the vLLM generator, the export and the stage-2
examples run it so rank-divergent inputs fail at once instead of hanging a collective."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tests.tp.launch import spawn


def _check(rank: int) -> list[str]:
    from kvt.dist import LockstepError, tp

    tp.lockstep_check("same", {"rows": ["a", "b"], "n": 3})
    tp.lockstep_check("same tensor", torch.arange(6).reshape(2, 3))
    errs = []
    for tag, obj in (("value", rank == 2), ("tensor", torch.ones(2) * (rank == 1)), (f"site{rank % 2}", 0)):
        with pytest.raises(LockstepError) as e:
            tp.lockstep_check(tag, obj)
        errs.append(str(e.value))
    tp.lockstep_check("after", 1)   # the group still works after a failed check
    return errs


def test_lockstep_check_names_the_differing_ranks() -> None:
    errs = spawn(_check, 3, "gloo")
    assert errs[0] == errs[1] == errs[2]
    value, tensor, site = errs[0]
    assert value.startswith("ranks [2] differ from rank 0 at 'value'")
    assert tensor.startswith("ranks [1] differ from rank 0 at 'tensor'")
    assert site.startswith("ranks [1] differ from rank 0 at 'site0'") and "rank 1 'site1'" in site


def test_lockstep_check_is_free_at_world_1() -> None:
    from kvt.dist import tp

    assert tp.world == 1
    tp.lockstep_check("anything", object())


def _requests(rank: int):  # noqa: ANN202
    from kvt.gen.base import GenRequest

    return [GenRequest(row_id=f"r{i}|first", prompt_ids=(5, 6, 7), messages=None, thinking=False, max_new=8,
                       sampling=None, seed=i, stop_ids=frozenset({2})) for i in range(3 + rank)]


def _vllm(rank: int) -> str:
    from kvt.config.load import load_globals
    from kvt.config.schema import VllmServer
    from kvt.dist import LockstepError
    from kvt.gen import vllm as V
    from tests.evals.h_evals_util import ChatTok

    srv = VllmServer(name="fake-srv", model="m", port=1, devices=(0,), gpu_memory_utilization=0.5,
                     max_model_len=10_000, inflight=4, shm_gb=1.0, build_chunk=4096, attempts=1)
    g = V.VllmGenerator(srv, tok=ChatTok(61), loop=load_globals().loop)
    with pytest.raises(LockstepError, match=r"ranks \[1\] differ from rank 0 at 'vllm requests'"):
        g.run(_requests(rank), lambda r: None, done=frozenset())
    return "ok"


def test_vllm_generator_refuses_rank_divergent_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.gen import vllm as V

    monkeypatch.setenv(V.RUN_ENV, str(tmp_path / "run"))
    assert spawn(_vllm, 2, "gloo") == ["ok", "ok"]


def _export(rank: int, out: str) -> str:
    from kvt.dist import LockstepError, tp
    from kvt.gen.vllm_slots import ExportGenerator

    reqs = _requests(0)
    ExportGenerator(Path(out) / "same", None, write=tp.is_main).run(reqs, lambda r: None, done=frozenset())
    done = frozenset({"r0|first"}) if rank else frozenset()    # a rank that read another state of the directory
    with pytest.raises(LockstepError, match="'vllm export plan'"):
        ExportGenerator(Path(out) / "diverged", None, write=tp.is_main).run(reqs, lambda r: None, done=done)
    return "ok"


def test_export_refuses_a_rank_divergent_plan(tmp_path: Path) -> None:
    assert spawn(_export, 2, "gloo", str(tmp_path)) == ["ok", "ok"]


def _examples(rank: int) -> str:
    from kvt import fit
    from kvt.dist import LockstepError, tp
    from tests.tp.test_stage2_data_tp import _data

    fit._examples_key = lambda fi: None
    fit._build_stage2_data = lambda fi: _data(3 if rank == 0 else 0)
    assert [e.head for e in fit.stage2_data(None).train] == [3, 3]   # type: ignore[arg-type]  # rank 0's, checked
    with pytest.raises(LockstepError, match="'stage-2 examples'"):    # what the check catches: per-rank examples
        tp.lockstep_check("stage-2 examples", fit.examples_summary(_data(3 if rank == 0 else 0)))
    return "ok"


def test_stage2_examples_are_checked_across_ranks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    assert spawn(_examples, 2, "gloo") == ["ok", "ok"]
