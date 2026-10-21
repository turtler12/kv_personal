"""Stage-1 round 3 equivalence (CPU): (1) the durable stats file is written by the background writer from a host
snapshot that holds exactly the returned moments (a failed write raises at ``join_writes``); (2) ``kvt.fit.moments``
reads a cached file while the models load and gives the same moments as a plain load; (3) the element-wise fusion
(``kvt.models.fuse``) leaves a CPU model untouched (the CUDA side is ``stage1_r3_gpu_check.py``)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.config.load import load_globals
from kvt.stats.capture import capture_moments, join_writes, write_behind
from kvt.stats.moments import load_moments, moment_tensors, save_moments
from kvt.store import atomic
from kvt.store.checkpoint import Checkpoint
from tests.stage1.stage1_helpers import SPEED, docset, gqa_pair, groups_of


def test_background_stats_save_holds_the_returned_moments(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    saved: list = []
    m = capture_moments(src, tgt, docset(5, 0), *groups_of(src, tgt), stride=2, target_cov=True,
                        ckpt=Checkpoint("mom", {"f": 1}, root=tmp_path), speed=SPEED, log=lambda s: None,
                        save=saved.append)
    join_writes()
    (host,) = saved
    assert host.n_docs == m.n_docs == 5 and host.docs_sha == m.docs_sha
    want = moment_tensors(m.groups)
    for name, t in moment_tensors(host.groups).items():
        assert t.device.type == "cpu" and torch.equal(t, want[name]), name
        assert t.data_ptr() != want[name].data_ptr()        # a snapshot, not the live sums


def test_failed_background_write_raises_at_join() -> None:
    def broken() -> None:
        raise OSError("disk full")

    write_behind(broken)
    with pytest.raises(OSError, match="disk full"):
        join_writes()
    join_writes()                                            # reported once


def test_preread_file_loads_like_the_path(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    m = capture_moments(src, tgt, docset(4, 0), *groups_of(src, tgt), stride=2, target_cov=False,
                        ckpt=Checkpoint("mom", {"f": 1}, root=tmp_path / "ck"), speed=SPEED, log=lambda s: None)
    path = tmp_path / "moments.safetensors"
    save_moments(path, m, source=src.spec, receiver=tgt.spec, context_len=44,
                 slot_schemes={"source": "s", "receiver": "s"}, rules=load_globals(), tgt=tgt.cache)
    a, b = load_moments(path), load_moments(path, data=atomic.read_bytes(path))
    assert (a.n_docs, a.docs_sha, a.stride) == (b.n_docs, b.docs_sha, b.stride)
    tb = moment_tensors(b.groups)
    for name, t in moment_tensors(a.groups).items():
        assert torch.equal(t, tb[name]), name


def test_fusion_leaves_cpu_models_eager() -> None:
    import sys

    from transformers import Qwen3Config, Qwen3ForCausalLM

    from kvt.models.fuse import fuse_elementwise

    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                         num_attention_heads=2, num_key_value_heads=1, head_dim=16))
    modeling = sys.modules[type(model).__module__]
    rope = modeling.apply_rotary_pos_emb
    fuse_elementwise(model)
    assert modeling.apply_rotary_pos_emb is rope
    assert not any("forward" in vars(mod) for mod in model.modules())
