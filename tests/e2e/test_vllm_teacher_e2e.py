"""``stage2.teacher = "vllm"`` on the tiny DeepSeek-V4 Flash -> Pro pair (CPU): one capture step (teacher, Pro up)
after the shared stats step and before the fit (Pro down); with an in-process fake of the vLLM teacher backed by the
tiny HF receiver, the map equals the HF map (same stats key, moments and stage-1 base; stage-2 curve from the preloaded
memo = the lazy teacher's), its fit runs no teacher forward and nothing else reads a server."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tests.e2e import e2e_util as E
from tests.e2e.test_vllm_rows_e2e import PAIR, PIPELINE, _Fakes, _tree

VT_PIPELINE = PIPELINE.replace('maps = ["kvm", "kvm_vllm"]', 'maps = ["kvm", "kvm_vt"]')


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("tiny")


def test_vllm_teacher_plan_and_map_equal_hf(tmp_path: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt import fit as fit_mod
    from kvt import paths
    from kvt.gen import vllm, vllm_source
    from kvt.pipeline.base import StepContext
    from kvt.pipeline.dag import plan_lines
    from kvt.store.atomic import load_safetensors
    from kvt.train.batching import PairObjective

    speed = replace(E.SPEED, two_phase=True)
    monkeypatch.setattr(E, "SPEED", speed)
    dag, specs = _tree(tmp_path, tiny, monkeypatch, second=("kvm_vt", "stage2.teacher"), pipeline=VT_PIPELINE)
    cap = [n for k, n in dag.steps.items() if k.kind == "capture"]
    assert [(n.spec.args["role"], n.spec.args["server_up"], n.spec.args["map"]) for n in cap] == [
        ("teacher", "pro-srv", "kvm_vt")]
    teacher = cap[0]
    stats = [n for k, n in dag.steps.items() if k.kind == "stats"]
    assert len(stats) == 1 and "servers_down" not in stats[0].spec.args   # shared with the HF map, the HF stats step
    fits = {str(n.spec.args["map"]): n for k, n in dag.steps.items() if k.kind == "fit"}
    assert stats[0].key in teacher.deps and {stats[0].key, teacher.key} <= set(fits["kvm_vt"].deps)
    assert fits["kvm_vt"].spec.args["servers_down"] == ["pro-srv"]
    assert "servers_down" not in fits["kvm"].spec.args and teacher.key not in fits["kvm"].deps
    assert fits["kvm_vt"].res.two_phase == fits["kvm"].res.two_phase
    order = [k for k in dag.topo() if k in {stats[0].key, teacher.key, fits["kvm_vt"].key}]
    assert order == [stats[0].key, teacher.key, fits["kvm_vt"].key]
    text = "\n".join(plan_lines(dag))
    assert f"capture teacher {PAIR}:kvm_vt [pro-srv up] disk ~" in text, text
    assert "[pro-srv DOWN]" in text and "flash-srv" not in text, text

    fakes = _Fakes(specs)

    def no_source(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("teacher-only: no source / receiver rows from a server")

    monkeypatch.setattr(vllm_source, "VllmSource", no_source)
    monkeypatch.setattr(vllm_source, "VllmTeacher", fakes.teacher)
    monkeypatch.setattr(vllm, "server_up", lambda name: True)
    forwards: list[bool] = []
    real_forward = PairObjective._teacher_forward

    def forward(self, ex, cfg=None):  # noqa: ANN001, ANN202
        forwards.append(bool(getattr(self.teacher, "strict", False)))
        return real_forward(self, ex, cfg)

    monkeypatch.setattr(PairObjective, "_teacher_forward", forward)
    loads: list[tuple[str, str]] = []
    real_load = fit_mod.Models._load

    def load(self, role):  # noqa: ANN001, ANN202
        loads.append((self.fi.name, role))
        return real_load(self, role)

    monkeypatch.setattr(fit_mod.Models, "_load", load)
    ctx = StepContext(gpus=(0,), speed=speed, hot=paths.hot_root(), durable=paths.durable_root(), attempt=1,
                      log=lambda m: None)
    for k in dag.topo():
        node = dag.steps[k]
        if k.kind not in ("weights", "capture", "stats", "fit"):
            continue
        node._body = None
        if not node.done():
            node.run(ctx)
            node._body = None
        assert node.done(), k
    assert forwards and not any(forwards)   # the HF map's lazy teacher ran; the preloaded memo's never did
    assert ("kvm_vt", "source") in loads and ("kvm_vt", "receiver") in loads   # stage 1 + student on HF as today
    n_examples = 3                                   # 2 train + 1 held-out corpus docs, one teacher pass each
    assert fakes.calls == [("pro-srv", "teacher")] * n_examples
    memo = list(paths.teacher_path("tiny-dsv4_pro", "x").parent.glob("vllm-*/*.safetensors"))
    assert len(memo) == n_examples

    recs = {json.loads(r.read_text())["map_name"]: json.loads(r.read_text())
            for r in paths.hot("maps").glob("*/*/record.json")}
    a, b = recs["kvm"], recs["kvm_vt"]
    assert a["stats_key"] == b["stats_key"] and a["run_key"] != b["run_key"]
    assert b["method"]["stage2"]["teacher"] == "vllm" and "teacher" not in a["method"]["stage2"]
    assert b["train_servers"] == {"receiver": "pro-srv"} and "train_servers" not in a
    assert len(list(paths.hot("stats").glob("*/*/moments.safetensors"))) == 1
    assert a["stage1"]["digest"] == b["stage1"]["digest"]
    ca, cb = a["stage2"]["curve"], b["stage2"]["curve"]
    assert [s for s, _ in ca] == [s for s, _ in cb]
    assert [x for _, x in cb] == pytest.approx([x for _, x in ca], rel=1e-5, abs=1e-7)
    moments = [load_safetensors(p)[0] for p in paths.hot("stats").glob("*/*/moments.safetensors")]
    assert all(torch.isfinite(t).all() for t in moments[0].values())
