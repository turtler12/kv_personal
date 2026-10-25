"""Tensor-parallel maps and runner on the CPU (gloo, spawned ranks / torchrun): a rank's mapped cache (SlotMap through
``kvt.maps.bridge`` into a head-sharded tiny Ministral3 receiver from a replicated tiny Qwen3 source) equals the
matching head columns of the TP-1 mapped cache, and the receiver's logits over it equal TP 1; a ``TrainableMap(...,
tp=plan)`` starts at the TP-1 init's columns, maps to its columns, and ``fold(gather=True)`` / ``gather_heads`` give
back the whole map (also with KV heads replicated, TP 4 on 2 heads); only rank 0 writes eval rows; ``torchrun``
launches join the group with the runner's pid as the ranks' parent; the runner launches a ``Resources.tp`` step under
torchrun with the threads split; ``tp_layout`` only reads the HF config when tensor parallelism is considered."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.pipeline.test_pipeline_runner import drive, env, make_dag, make_runner, pipe, runs  # noqa: F401 - fixture
from tests.tp.launch import spawn

TOL = 1e-5
THREADS = 4
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module", autouse=True)
def kvt_roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """KVT_HOT / KVT_DURABLE on tmp dirs (inherited by the spawned ranks)."""
    base = tmp_path_factory.mktemp("kvt_roots_tp_maps")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.fixtures.tiny_models import build

    root = tmp_path_factory.mktemp("tiny_tp_maps")
    for name in ("qwen3", "mistral3"):
        build(name, root)
    return root


def _rel(got: torch.Tensor, ref: torch.Tensor) -> float:
    got, ref = got.detach().float().cpu(), ref.detach().float().cpu()
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-12))


def _random_map(src_layers: int, src_width: int, n_target: int, heads: int, hd: int, *, seed: int = 0,  # noqa: ANN202
                per_head: bool = True):
    """A SlotMap of every target (layer, k / v) over two source layers: shared x_mean on k, per-head x_mean on v
    (``per_head``), y_mean everywhere, an MLP residual on layer 1's k."""
    from kvt.maps.artifact import MlpResidual, SlotLayerMap, SlotMap

    g = torch.Generator().manual_seed(seed)

    def rnd(*shape: int, scale: float = 0.1) -> torch.Tensor:
        return torch.randn(*shape, generator=g) * scale

    d_in, d_out = 2 * src_width, heads * hd
    layers = []
    for t in range(n_target):
        for s in ("k", "v"):
            mlp = None
            if t == 1 and s == "k":
                mlp = MlpResidual(up=rnd(d_in, 8), b1=rnd(8), down=rnd(8, d_out), activation="gelu_erf")
            layers.append(SlotLayerMap(target_layer=t, target_slot=s,
                                       inputs=((t % src_layers, s), ((t + 1) % src_layers, s)), heads=heads,
                                       W=rnd(d_in, d_out), x_mean=rnd(heads if per_head and s == "v" else 1, d_in),
                                       y_mean=rnd(d_out), mlp=mlp))
    ident = {"name": "tiny"}
    return SlotMap(source=ident, receiver=ident, n_target_layers=n_target, layers=tuple(layers), meta={})


def _adapter(spec, placement):  # noqa: ANN001, ANN202
    from kvt.models.gqa import GqaAdapter, load_text_model

    model, dmap = load_text_model(spec, placement, dtype=torch.float32)
    return GqaAdapter.from_model(spec, model, dmap, placement)


# ------------------------------------------------------------------------------------------------- mapped cache
def _mapped(rank: int, root: str) -> dict[str, float]:
    """One rank: the TP-1 receiver and this rank's shard over the same source + map; errors of the local mapped
    cache (RoPE stripped again) against the TP-1 cache's columns, and of the logits decoded over it."""
    from kvt.dist import tp
    from kvt.dist.shard import tp_placement
    from kvt.maps.bridge import mapped_prefix
    from kvt.models.base import Placement
    from tests.fixtures.tiny_models import build

    cpu = Placement(devices=("cpu",))
    src_fx, recv_fx = build("qwen3", Path(root)), build("mistral3", Path(root))
    src, ref, sh = _adapter(src_fx.spec, cpu), _adapter(recv_fx.spec, cpu), _adapter(recv_fx.spec, tp_placement())
    plan = sh.tp
    assert plan is not None and plan.world == tp.world
    hd = ref.head_dim
    slot_map = _random_map(src.cache.n_layers, src.cache.slot("k").width, ref.cache.n_layers, ref.n_kv, hd)
    local = slot_map.shard(plan)
    assert local.shard(plan) is local and slot_map.shard(None) is slot_map
    assert all(m.heads == plan.n_kv_local and m.W.shape[1] == plan.n_kv_local * hd for m in local.layers)
    cols = slice(plan.kv.start * hd, plan.kv.stop * hd)
    total, prefix = 30, 20
    vocab = min(a.model.get_input_embeddings().num_embeddings for a in (src, ref))
    ids = torch.randint(5, vocab, (1, total), generator=torch.Generator().manual_seed(7))
    errs: dict[str, float] = {}
    with torch.no_grad():
        caches = {}
        for name, recv, m in (("ref", ref, slot_map), ("tp", sh, slot_map), ("tp_pre", sh, local)):
            caches[name] = mapped_prefix(src, recv, m, ids[:, :prefix], map_dtype=torch.float32)
        rs = ref.to_slots(caches["ref"])
        for name in ("tp", "tp_pre"):
            ss = sh.to_slots(caches[name])
            for k in ("k", "v"):
                for layer, (a, b) in enumerate(zip(rs[k], ss[k], strict=True)):
                    errs[f"{name} {k}{layer}"] = _rel(b, a[..., cols])
        pos = torch.arange(prefix, total)[None]
        r = ref.forward(ids[:, prefix:], caches["ref"], position_ids=pos, logits_to_keep=0)
        s = sh.forward(ids[:, prefix:], caches["tp"], position_ids=pos, logits_to_keep=0)
        errs["logits"] = _rel(s.logits, r.logits)
    return errs


def test_mapped_cache_is_the_local_head_columns(tiny_root: Path) -> None:
    for errs in spawn(_mapped, 2, "gloo", str(tiny_root), threads=THREADS):
        bad = {k: v for k, v in errs.items() if not v <= TOL}
        assert not bad, bad


# ------------------------------------------------------------------------------------------------- trainable map
def _plan(rank: int, world: int, n_kv: int, hd: int):  # noqa: ANN202
    from kvt.dist.shard import ShardPlan, kv_slice, q_slice

    n_q = 2 * n_kv
    return ShardPlan(rank=rank, world=world, n_q=n_q, n_kv=n_kv, head_dim=hd, q=q_slice(n_q, n_kv, world, rank),
                     kv=kv_slice(n_kv, world, rank))


def _trainable(rank: int, kind: str) -> dict[str, float]:
    """One rank: TP-1 and this rank's TrainableMap from the same seed; trained parameters set to random values (the
    rank's columns of the TP-1 ones); errors of the mapped slots against the TP-1 columns and of the gathered folds."""
    from kvt.config.schema import FullAdapter, LowRankAdapter, MlpAdapter
    from kvt.dist import tp
    from kvt.maps.artifact import gather_heads
    from kvt.maps.trainable import TrainableMap

    n_kv, hd, width, n_src = 2, 8, 16, 3
    base = _random_map(n_src, width, 3, n_kv, hd, seed=1, per_head=kind != "mlp")   # mlp: centred on mean 0
    plan = _plan(rank, tp.world, n_kv, hd)
    cfg = {"lowrank": LowRankAdapter(rank=4, init_std=0.1, alpha=None, train_means=True),
           "mlp": MlpAdapter(hidden=6, activation="gelu_erf", init_std=0.1, train_means=False),
           "full": FullAdapter(train_means=True)}[kind]
    torch.manual_seed(3)
    full = TrainableMap(base, cfg, ("k", "v"))
    torch.manual_seed(3)
    mine = TrainableMap(base, cfg, ("k", "v"), tp=plan)
    cols = slice(plan.kv.start * hd, plan.kv.stop * hd)
    errs: dict[str, float] = {}
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        local = dict(mine.named_parameters())
        for name, p in full.named_parameters():
            q = local[name]
            whole = q.shape == p.shape                  # input side (A, U, b1): whole; else this rank's columns
            errs[f"init {name}"] = float((q - (p if whole else p[..., cols])).abs().max())   # the same draw
            p.copy_(torch.randn(p.shape, generator=g) * 0.1)
            q.copy_(p if whole else p[..., cols])
        src = {s: [torch.randn(2, 5, width, generator=g) for _ in range(n_src)] for s in ("k", "v")}
        a, b = full(src), mine(src)
        for s in ("k", "v"):
            for t, (x, y) in enumerate(zip(a[s], b[s], strict=True)):
                errs[f"map {s}{t}"] = _rel(y, x[..., cols])
        whole, gathered = full.fold(), mine.fold(gather=True)
        assert whole.target_slots() == gathered.target_slots()
        for m, n in zip(whole.layers, gathered.layers, strict=True):
            assert m.structure() == n.structure()
            for key, t in m.tensors().items():
                errs[f"fold {m.target_layer}.{m.target_slot}.{key}"] = _rel(n.tensors()[key], t)
        rt = gather_heads(base.shard(plan), plan)
        assert rt.digest() == base.digest()             # shard -> gather is the identity, bit for bit
    return errs


@pytest.mark.parametrize(("kind", "world"), [("lowrank", 2), ("mlp", 2), ("full", 2), ("lowrank", 4)])
def test_trainable_map_holds_its_columns(kind: str, world: int) -> None:
    for errs in spawn(_trainable, world, "gloo", kind, threads=2):
        bad = {k: v for k, v in errs.items() if not v <= TOL}
        assert not bad, bad


# ------------------------------------------------------------------------------------------------- rank 0 writes
class _Row:
    served: dict[str, str] = {}

    def __init__(self, rid: str) -> None:
        self.rid = rid

    def to_json(self) -> dict[str, object]:
        return {"rid": self.rid, "text": "x"}


def _writer(rank: int, path: str) -> int:
    from kvt.evals.run import _Writer

    w = _Writer(Path(path), {"format": "t", "result_key": "k"}, pin_from_rows=False)
    for i in range(3):
        w(_Row(f"r{i}|first"))      # a rank other than 0 opening the same RowLog would raise "held by another writer"
    w.close()
    return w.n


def test_only_rank_0_writes_rows(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    assert spawn(_writer, 2, "gloo", str(path), threads=1) == [3, 3]
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert len(lines) == 4 and sum("header" in x for x in lines) == 1


# ------------------------------------------------------------------------------------------------- torchrun
PROBE = """
import json, os, sys
sys.path.insert(0, {repo!r})
from kvt.pipeline.tensor_parallel import join, launched
from kvt.pipeline.steps import _owner_pid
from kvt.dist import tp
join()
print("PROBE " + json.dumps({{"rank": tp.rank, "world": tp.world, "launched": launched(), "owner": _owner_pid(),
                             "agreed": tp.agree_obj(["from", tp.rank]), "min": tp.agree_min(10 + tp.rank)}}),
      flush=True)
tp.shutdown()
"""


def test_torchrun_ranks_join_with_the_launcher_as_owner(tmp_path: Path) -> None:
    from kvt.pipeline.tensor_parallel import torchrun_argv

    script = tmp_path / "probe.py"
    script.write_text(PROBE.format(repo=str(REPO)))
    argv = torchrun_argv([sys.executable, str(script)], 2)
    assert argv[:5] == [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"})
    out, _ = proc.communicate(timeout=300)
    text = out.decode(errors="replace")
    assert proc.returncode == 0, text
    dec = json.JSONDecoder()     # the ranks share the pipe: two probes can land on one line
    got = sorted((dec.raw_decode(x)[0] for x in text.split("PROBE ")[1:]), key=lambda d: d["rank"])
    assert [d["rank"] for d in got] == [0, 1] and all(d["world"] == 2 and d["launched"] for d in got), text
    assert all(d["owner"] == proc.pid for d in got)            # the pid the runner writes into the ledger rows
    assert all(d["agreed"] == ["from", 0] and d["min"] == 10 for d in got)


def test_runner_launches_a_tp_step_under_torchrun(env: Path) -> None:  # noqa: F811 - the runner tests' fixture
    from dataclasses import replace

    from kvt.pipeline.ledger import Ledger
    from kvt.pipeline.runner import EXIT_OK

    led = Ledger(env / "ledger.sqlite")
    dag, keys = make_dag(env, {"t": {"gpus": 2, "threads": 8}}, led)
    node = dag.steps[keys["t"]]
    node.res = replace(node.res, tp=2)
    assert drive(make_runner(env, dag, led, pipe(2)), timeout=300) == EXIT_OK
    rs = runs(env)
    assert len(rs) == 2                                          # one record per rank process
    assert all(r["gpus"] == "0,1" and r["omp"] == "4" for r in rs)
    row = led.row(keys["t"])
    assert row["status"] == "done" and row["pid"] is None
    start = next(e for e in led.events(keys["t"]) if e["event"] == "start")
    assert start["detail"]["pid"] not in {r.get("pid") for r in rs}   # the ledger tracks torchrun, not a rank


# ------------------------------------------------------------------------------------------------- plan
def test_plan_layout_reads_the_config_only_for_tp() -> None:
    from kvt.config.load import load_model
    from kvt.models.placement import GB, Gpus, LayoutError
    from kvt.models.placement import tp_layout as plan_layout

    small, big = load_model("qwen3-1.7b"), load_model("mistral-128b")

    def refuse(spec):  # noqa: ANN001, ANN202
        raise AssertionError(f"read the config of {spec.name}")

    lay = plan_layout(None, small, Gpus(2, 288 * GB), 8192, train=False, degree="auto", hf_config=refuse)
    assert lay.tp == 1 and lay.gpus == 1
    lay = plan_layout(None, big, Gpus(2, 288 * GB), 8192, train=False, degree="off", hf_config=refuse)
    assert lay.tp == 1
    cfg = SimpleNamespace(num_attention_heads=96, vocab_size=131072, hidden_size=12288, tie_word_embeddings=False)
    lay = plan_layout(None, big, Gpus(2, 288 * GB), 8192, train=False, degree="auto", hf_config=lambda s: cfg)
    assert lay.tp == 2 and lay.gpus == 2
    assert plan_layout(None, big, Gpus(2, None), 8192, train=False, degree="auto", hf_config=refuse).tp == 1   # CPU
    # "auto" with no power-of-2 degree fitting the pod (TP 2 of the 128B over 3 H200s does not fit; TP 4 needs 4
    # GPUs): the layer split, as with "off"; an explicit degree that does not fit stays an error
    src = load_model("ministral-3b")
    off = plan_layout(src, big, Gpus(3, 141 * GB), 32768, train=True, degree="off", hf_config=refuse)
    lay = plan_layout(src, big, Gpus(3, 141 * GB), 32768, train=True, degree="auto", hf_config=lambda s: cfg)
    assert lay == off and lay.tp == 1 and lay.gpus == 3
    with pytest.raises(LayoutError):
        plan_layout(src, big, Gpus(3, 141 * GB), 32768, train=True, degree=2, hf_config=lambda s: cfg)
    lay = plan_layout(src, big, Gpus(4, 141 * GB), 32768, train=True, degree="auto", hf_config=lambda s: cfg)
    assert lay.tp == 4 and lay.gpus == 4
