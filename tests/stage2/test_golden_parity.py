"""Numeric parity with the OLD stage 2 (``~/kvt_ref/kvt/distill.py`` DocObjective + its unbatched loop) on a tiny
fp32 Qwen3 pair through the real GqaAdapter: per-doc losses, held-out KLs, step-0 gradients and the adapter after two
AdamW steps; plus the reverse-KL, top-K, mlp-adapter and per-layer objectives. Golden data:
``tests/golden/D-stage2/old_distill.safetensors`` (written by ``capture_old.py`` with the old venv)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from kvt.config.schema import FixedBest
from kvt.data.base import Example
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.maps.trainable import TrainableMap, _name
from kvt.models.base import Placement
from kvt.store.checkpoint import Checkpoint
from kvt.train.batching import PairObjective, Stage2Speed, per_layer_layers
from kvt.train.loop import stage2_rules, step_examples, train_loop
from kvt.train.loss_terms import teacher_topk
from kvt.train.teacher import TeacherCache
from tests.stage2.conftest import Logs, ScriptedStop, distill_cfg, loss_cfg, optim_cfg

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "D-stage2" / "old_distill.safetensors"
SPEED = Stage2Speed(train_batch=1, heldout_batch=1, train_tokens=10 ** 9, heldout_tokens=10 ** 9, recompute=False,
                    src_cache_bytes=0)
TOL = 2e-5


@pytest.fixture(scope="module")
def gold(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    root = tmp_path_factory.mktemp("roots_d")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(root / "hot"))
        mp.setenv("KVT_DURABLE", str(root / "durable"))
        yield _gold(tmp_path_factory)


def _gold(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN202
    from safetensors import safe_open
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from kvt.models.gqa import GqaAdapter
    from tests.fixtures.tiny_models import build

    with safe_open(str(GOLDEN), "pt") as f:
        meta = json.loads(f.metadata()["golden"])
        tensors = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
    tiny = build("qwen3", tmp_path_factory.mktemp("tiny_d"))

    def model(prefix: str, layers: int, hidden: int, train: bool) -> GqaAdapter:
        cfg = Qwen3Config(vocab_size=97, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256,
                          rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
                          tie_word_embeddings=False, pad_token_id=0, bos_token_id=None, eos_token_id=2)
        m = Qwen3ForCausalLM(cfg).float().eval()
        sd = {k[len(prefix):]: v for k, v in tensors.items() if k.startswith(prefix)}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not unexpected and all("rotary" in k for k in missing), (missing, unexpected)
        m.requires_grad_(False)
        spec = replace(tiny.spec, name=f"gold-{prefix[:-1]}", geometry={"layers": layers, "kv_heads": 2,
                                                                         "head_dim": 16})
        return GqaAdapter.from_model(spec, m, {"": "cpu"}, Placement(("cpu",)), train=train)

    src, tgt = model("src.", 2, 32, False), model("tgt.", 3, 48, True)
    layers = []
    for t, band in meta["bands"].items():
        for s in ("k", "v"):
            layers.append(SlotLayerMap(target_layer=int(t), target_slot=s, inputs=tuple((b, s) for b in band), heads=2,
                                       W=tensors[f"map.L{t}.{s}.W"], x_mean=tensors[f"map.L{t}.{s}.x_mean"],
                                       y_mean=tensors[f"map.L{t}.{s}.y_mean"]))
    base = SlotMap(source=src.spec.identity(), receiver=tgt.spec.identity(), n_target_layers=3, layers=tuple(layers),
                   meta={})

    def examples(docs: list[list[int]], conts: list[int], tag: str) -> list[Example]:
        return [Example(id=f"{tag}{i}", prefix=tuple(d[:-c]), cont=tuple(d[-c:]), thinking=None, group=str(i))
                for i, (d, c) in enumerate(zip(docs, conts, strict=True))]

    n = len(meta["train"])
    train = examples(meta["train"], meta["conts"][:n], "t")
    held = examples(meta["heldout"], meta["conts"][n:], "h")
    return meta, tensors, src, tgt, base, train, held


def _tmap(base: SlotMap, tensors: dict, prefix: str = "init", adapter: str = "lowrank") -> TrainableMap:
    cfg = distill_cfg(adapter=adapter).adapter
    cfg = replace(cfg, rank=4, init_std=0.02) if adapter == "lowrank" else cfg
    tm = TrainableMap(base, cfg, ["k", "v"])
    parts = {"lowrank": (("A", "A"), ("B", "B")), "mlp": (("U", "up"), ("b1", "b1"), ("V", "down"))}[adapter]
    with torch.no_grad():
        for t in range(3):
            for s in ("k", "v"):
                for mine, old in parts:
                    getattr(tm, _name(t, s, mine)).copy_(tensors[f"{prefix}.L{t}.{s}.{old}"])
    return tm


def _rel(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).norm() / want.norm().clamp_min(1e-12))


def _obj(src, tgt, **loss: object):  # noqa: ANN001, ANN202
    cfg = loss_cfg(**loss)
    return PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=1, disk_dir=None), teacher_topk=teacher_topk(cfg),
                         speed=SPEED, device="cpu", memo_train=True), cfg


def test_losses_heldout_and_grads(gold) -> None:  # noqa: ANN001
    meta, tensors, src, tgt, base, train, held = gold
    tm, (obj, cfg) = _tmap(base, tensors), _obj(src, tgt)
    assert obj.heldout_kls(held, tm) == pytest.approx(meta["heldout_before"], rel=TOL)
    idx = step_examples(0, len(train), 3)
    losses = [obj.loss([train[i]], tm, cfg).sum() for i in idx]
    assert [float(x.detach()) for x in losses] == pytest.approx(meta["train_losses"][0], rel=TOL)
    (sum(losses) / 3).backward()
    for t in range(3):
        for s in ("k", "v"):
            for part in ("A", "B"):
                got, want = getattr(tm, _name(t, s, part)).grad, tensors[f"grad0.L{t}.{s}.{part}"]
                assert _rel(got, want) < 1e-4, (t, s, part, _rel(got, want))


def test_two_optimizer_steps(gold, tmp_path: Path) -> None:  # noqa: ANN001
    meta, tensors, src, tgt, base, train, held = gold
    tm, (obj, cfg) = _tmap(base, tensors), _obj(src, tgt)
    c = meta["cfg"]
    optim = optim_cfg(steps=2, eff_batch=3, lr=c["lr"], schedule="cosine", warmup_frac=c["warmup_frac"],
                      weight_decay=c["weight_decay"], grad_clip=c["grad_clip"])
    step_losses = []

    def step_loss(examples):  # noqa: ANN001, ANN202
        total = 0.0
        for e in examples:
            loss = obj.loss([e], tm, cfg).sum() / len(examples)
            loss.backward()
            total += float(loss.detach())
        step_losses.append(total)
        return torch.tensor(total)

    res = train_loop(tm, train, optim=optim, every=1, stop=FixedBest(), rules=stage2_rules(), step_loss=step_loss, heldout_kl=lambda: obj.heldout_kl(held, tm),
                     ckpt=Checkpoint("gold", {}, root=tmp_path), ckpt_name="s2", stop_signal=ScriptedStop(),
                     log=Logs())
    assert step_losses == pytest.approx([sum(x) / 3 for x in meta["train_losses"]], rel=TOL)
    for t in range(3):
        for s in ("k", "v"):
            for part in ("A", "B"):
                got, want = getattr(tm, _name(t, s, part)).detach(), tensors[f"after.L{t}.{s}.{part}"]
                # AdamW's m / sqrt(v) amplifies the split-GEMM base product's ~1e-5 noise on tiny gradients
                assert _rel(got, want) < 1e-3, (t, s, part, _rel(got, want))
    want_after = sum(meta["heldout_after"]) / len(meta["heldout_after"])
    assert dict(res.curve)[2] == pytest.approx(want_after, rel=TOL)


@pytest.mark.parametrize(("name", "loss", "adapter"), [
    ("reverse", {"divergence": "reverse"}, "lowrank"), ("topk", {"teacher_topk": 8}, "lowrank"),
    ("mlp", {}, "mlp"), ("per_layer", {"attn_out": 0.5, "hidden": 0.25, "attn_map": 0.3, "layer_every": 2}, "lowrank")])
def test_objective_variants(gold, name: str, loss: dict, adapter: str) -> None:  # noqa: ANN001
    meta, tensors, src, tgt, base, train, _held = gold
    tm = _tmap(base, tensors, "mlp" if adapter == "mlp" else "init", adapter)
    obj, cfg = _obj(src, tgt, **loss)
    with torch.no_grad():
        got = [float(obj.loss([train[i]], tm, cfg)) for i in (0, 1)]
    assert got == pytest.approx(meta[name], rel=1e-4)
    if name == "per_layer":
        assert list(per_layer_layers(tgt.cache.n_layers, 2)) == meta["per_layer_layers"]
