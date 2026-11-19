"""CPU checks of the tensor-parallel launch of the hand-run commands (``kvt.cli``): ``kvt fit --stage1-only``,
``kvt step`` re-launch / run a tensor-parallel node under ``torchrun`` (as the runner does), a plain node in-process; ``kvt perf`` needs ``--map`` or ``--preset``; and ``sdpa_no_cudnn`` drops cuDNN
from ``sdpa_first``'s priority list only inside it (no model, no GPU, no process is started)."""

from __future__ import annotations

import base64
import dataclasses
import json
import sys
from types import SimpleNamespace

import pytest

from kvt import cli
from kvt.models.placement import SOURCE_TP_ENV
from kvt.pipeline.base import Resources


class Exec(Exception):  # noqa: N818 - a sentinel, not an error
    """Raised by the fake ``os.execve``: carries the argv / env the command would have become."""

    def __init__(self, argv: list[str], env: dict[str, str]) -> None:
        super().__init__(argv)
        self.argv, self.env = argv, dict(env)


@pytest.fixture
def plain(monkeypatch: pytest.MonkeyPatch) -> None:
    """A plain (not torchrun) process whose ``os.execve`` raises :class:`Exec`."""
    import os

    import kvt.pipeline.tensor_parallel as tpmod

    monkeypatch.setattr(tpmod, "launched", lambda: False)

    def execve(path: str, argv: list[str], env: dict[str, str]) -> None:
        raise Exec(list(argv), env)

    monkeypatch.setattr(os, "execve", execve)


def _torchrun(argv: list[str], n: int, tail: list[str]) -> None:
    assert argv[:5] == [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={n}"]
    assert argv[5:7] == ["-m", "kvt.pipeline._exec_argv"]
    assert json.loads(base64.urlsafe_b64decode(argv[7]).decode()) == [sys.executable, "-m", "kvt", *tail]
    assert len(argv) == 8


def test_torchrun_child_argv_is_opaque_and_restored_verbatim(monkeypatch: pytest.MonkeyPatch) -> None:
    import kvt.pipeline._exec_argv as restore
    from kvt.pipeline.tensor_parallel import torchrun_argv

    child = ["relative-command", "--nu", "4,8", "", "--nnodes=not-a-torchrun-option"]
    launch = torchrun_argv(child, 2)
    assert all(part not in launch for part in child)

    called = []
    monkeypatch.setattr(sys, "argv", launch[6:])
    monkeypatch.setattr(restore.os, "execvp", lambda executable, argv: called.append((executable, argv)))
    restore.main()
    assert called == [(child[0], child)]


def test_nu_sweep_relaunches_under_torchrun(plain: None, monkeypatch: pytest.MonkeyPatch) -> None:
    import kvt.perf

    seen = {}

    def degree(pair: str, *, map_name: str | None, preset: str | None) -> int:
        seen.update(pair=pair, map=map_name, preset=preset)
        return 4

    monkeypatch.setattr(kvt.perf, "perf_degree", degree)
    tail = ["fit", "--pair", "a__b", "--map", "m", "--stage1-only", "--nu", "4,8"]
    monkeypatch.setattr(sys, "argv", ["kvt", *tail])
    with pytest.raises(Exec) as got:
        cli.main(tail)
    _torchrun(got.value.argv, 4, tail)
    assert seen == {"pair": "a__b", "map": "m", "preset": None}


def test_nu_sweep_plain_at_degree_one(plain: None, monkeypatch: pytest.MonkeyPatch) -> None:
    import kvt.fit
    import kvt.perf

    monkeypatch.setattr(kvt.perf, "perf_degree", lambda pair, **k: 1)
    monkeypatch.setattr(kvt.fit, "config_context", lambda pairs, maps: None)
    from kvt.config.schema import SpeedConfig

    fi = SimpleNamespace(pair=SimpleNamespace(speed=SpeedConfig()))
    monkeypatch.setattr(kvt.fit, "fit_inputs", lambda ctx, pair, m: fi)
    ran = []
    monkeypatch.setattr(kvt.fit, "nu_sweep", lambda fi, nus, **k: ran.append(nus) or "out")
    assert cli.main(["fit", "--pair", "a__b", "--map", "m", "--stage1-only", "--nu", "4,8"]) == 0
    assert ran == [(4, 8)]


def _planned(res: Resources) -> object:
    return lambda pipeline, gpus=None: SimpleNamespace(node=lambda key: SimpleNamespace(res=res))


def test_step_by_hand_relaunches_tp_node(plain: None, monkeypatch: pytest.MonkeyPatch) -> None:
    import kvt.pipeline.runner

    monkeypatch.setattr(kvt.pipeline.runner, "planned",
                        _planned(Resources(gpus=4, cpu_threads=32, host_ram_gb=1, tp=4, source_tp=True)))
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    tail = ["step", "eval-a__b/map:m/e/screen", "--pipeline", "p.toml"]
    monkeypatch.setattr(sys, "argv", ["kvt", *tail])
    with pytest.raises(Exec) as got:
        cli.main(tail)
    _torchrun(got.value.argv, 4, tail)
    assert got.value.env[SOURCE_TP_ENV] == "1" and got.value.env["OMP_NUM_THREADS"] == "8"


def test_step_by_hand_moldable_fit_relaunches_at_its_runtime_layout(plain: None, monkeypatch: pytest.MonkeyPatch) -> None:
    import kvt.pipeline.ledger
    import kvt.pipeline.runner

    lays = tuple(Resources(gpus=w, cpu_threads=8 * w, host_ram_gb=1, tp=w) for w in (2, 4))
    node = SimpleNamespace(
        key=SimpleNamespace(kind="fit"),
        spec=SimpleNamespace(args={}),
        res=dataclasses.replace(lays[-1], layouts=lays),
        resume_rels=lambda: (),
    )
    monkeypatch.setattr(kvt.pipeline.runner, "planned", lambda pipeline, gpus=None: SimpleNamespace(node=lambda k: node))
    monkeypatch.setattr(kvt.pipeline.ledger, "Ledger", lambda: SimpleNamespace(layout=lambda k: (2, 2)))
    tail = ["step", "fit-a__b/m", "--pipeline", "p.toml"]
    monkeypatch.setattr(sys, "argv", ["kvt", *tail])
    with pytest.raises(Exec) as got:
        cli.main(tail)
    _torchrun(got.value.argv, 2, tail)                       # the degree the runner picked, not the planned 4


def test_step_by_hand_plain_node_in_process(plain: None, monkeypatch: pytest.MonkeyPatch) -> None:
    import kvt.pipeline.runner
    import kvt.pipeline.steps

    monkeypatch.setattr(kvt.pipeline.runner, "planned", _planned(Resources(gpus=1, cpu_threads=8, host_ram_gb=1)))
    ran = []
    monkeypatch.setattr(kvt.pipeline.steps, "run_step", lambda p, k, **kw: ran.append((k, kw["from_runner"])) or 0)
    assert cli.main(["step", "fit-a__b/m", "--pipeline", "p.toml"]) == 0
    assert ran == [("fit-a__b/m", False)]


def test_step_from_runner_never_replans(plain: None, monkeypatch: pytest.MonkeyPatch) -> None:
    import kvt.pipeline.runner
    import kvt.pipeline.steps

    monkeypatch.setattr(kvt.pipeline.runner, "planned", lambda *a, **k: pytest.fail("planned by the runner already"))
    monkeypatch.setattr(kvt.pipeline.steps, "run_step", lambda p, k, **kw: 0)
    assert cli.main(["step", "fit-a__b/m", "--pipeline", "p.toml", "--from-runner"]) == 0


def test_perf_needs_map_or_preset() -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["perf", "--pair", "a__b", "--stage", "stage2"])
    assert cli.build_parser().parse_args(["perf", "--pair", "a__b", "--stage", "stage2", "--map", "m"]).map == "m"


def test_sdpa_no_cudnn_scoped(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch.nn.attention as attn
    from torch.nn.attention import SDPBackend

    from kvt.models import base

    order = (SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.MATH)
    monkeypatch.setattr(base, "sdpa_backends", lambda index: order)
    seen: list[list[object]] = []
    monkeypatch.setattr(attn, "sdpa_kernel", lambda backends, set_priority: seen.append(list(backends)))
    base.sdpa_first()
    with base.sdpa_no_cudnn():
        base.sdpa_first()
        with base.sdpa_no_cudnn():
            base.sdpa_first()
        base.sdpa_first()
    base.sdpa_first()
    no = [SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]
    assert seen == [list(order), no, no, no, list(order)]
