import copy

import pytest
import torch

from kvt_vllm.inkling_fixed_blocks import MODES, chunks, collect_chunk, merge_global, standalone_ids, used
from kvt_vllm.inkling_fixed_blocks_timing import gap_intervals, overlay_block
from kvt_vllm.inkling_training import STATES


def envelopes(length, offset=0):
    signatures = [dict(window=None if v % 6 == 5 else 5) for v in range(48)]
    result = []
    for rank in range(8):
        states = []
        for v, spec in enumerate(signatures):
            start = 0 if spec["window"] is None else max(0, length - 4)
            conv = max(0, length - 3)
            groups = {
                name: torch.arange(length - (start if name in STATES[:2] else conv), dtype=torch.float32).reshape(-1, 1)
                + offset
                + rank * 100
                + v
                for name in STATES
            }
            states.append(dict(kv_start=start, conv_start=conv, groups=groups))
        result.append(
            dict(
                identity={"same": True},
                snapshot=dict(rank=rank, prefix_length=length, signature=signatures, states=states),
            )
        )
    return result


class FakeArena:
    def __init__(self, envs, role):
        self.config = {
            "length": envs[0]["snapshot"]["prefix_length"],
            role: dict(identity=envs[0]["identity"], signature=envs[0]["snapshot"]["signature"]),
        }
        self.envs = envs

    def ready(self, role, rank):
        assert role == "source"
        return rank

    def tensor(self, key):
        _, rank, visit, state = key.split("/")
        return self.envs[int(rank)]["snapshot"]["states"][int(visit)]["groups"][state]


@pytest.mark.parametrize("mode", list(MODES))
def test_ipc_overlay_matches_original_cpu_block_merge(mode, monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    n, h = 2237, 12
    part = chunks(n, h)
    baseline = envelopes(n, offset=-20000)
    expected = copy.deepcopy(baseline)
    actual = copy.deepcopy(baseline)
    native = {
        (r, v, name): torch.empty_like(expected[r]["snapshot"]["states"][v]["groups"][name])
        for r in range(8)
        for v in range(5, 48, 6)
        for name in STATES[:2]
    }
    target = FakeArena(actual, "target")
    for c in part:
        m = len(standalone_ids(list(range(n)), h, c))
        src = envelopes(m, offset=c.start * 10)
        collect_chunk(native, expected, src, c, h, n)
        if used(c, mode) or c.from_end == 0:
            overlay_block(target, FakeArena(src, "source"), c, h, mode)
    for (r, v, name), value in native.items():
        merge_global(
            expected[r]["snapshot"]["states"][v]["groups"][name],
            baseline[r]["snapshot"]["states"][v]["groups"][name],
            value,
            part,
            h,
            name,
            mode,
        )
    for a, b in zip(actual, expected, strict=True):
        for x, y in zip(a["snapshot"]["states"], b["snapshot"]["states"], strict=True):
            assert all(torch.equal(x["groups"][name], y["groups"][name]) for name in STATES)


def test_mapped_intervals_are_complement_of_native_rows():
    part = chunks(65535, 12)
    for mode in MODES:
        for name in STATES[:2]:
            gaps = gap_intervals(part, mode, name)
            native = sum(c.stop - c.start for c in part if used(c, mode) and name in MODES[mode][2])
            assert sum(b - a for a, b in gaps) + native == 65535 - 12
    with pytest.raises(ValueError):
        gap_intervals(part, "half", "conv_k")


def test_pruned_mapper_preserves_reference_rows_and_only_writes_gaps(monkeypatch):
    from kvt_vllm.inkling_fixed_blocks_timing import GlobalMaps

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    torch.manual_seed(5)
    n, h = 2237, 12
    part = chunks(n, h)
    target = envelopes(n, offset=-10000)
    baseline = [e["snapshot"]["states"][5]["groups"]["cached_k"].clone() for e in target]
    columns = [torch.randn(n, 1).bfloat16() for _ in range(8)]
    embedding = torch.randn(n, 4).bfloat16()
    weight = torch.randn(20, 8).bfloat16()

    class Arena(FakeArena):
        def ready(self, *args):
            return None

        def tensor(self, key):
            if key == "embeddings":
                return embedding
            if key.startswith("source/"):
                return columns[int(key.split("/")[1])]
            return super().tensor(key)

    model = GlobalMaps.__new__(GlobalMaps)
    model.device = torch.device("cpu")
    model.batch_rows = 512
    model.entries = [(5, "cached_k", [5, 5], weight)]
    model.bytes = weight.numel() * weight.element_size()
    model.index_sha256 = "fixture"
    arena = Arena(target, "target")
    model.apply(arena, part, h, "half")
    joined = torch.cat(columns, 1)
    result = torch.empty((n, 8), dtype=torch.bfloat16)
    for start in range(h, n, 512):
        stop = min(n, start + 512)
        result[start:stop] = torch.cat([joined[start:stop], joined[start:stop], embedding[start:stop]], 1) @ weight
    gaps = gap_intervals(part, "half", "cached_k")
    for rank in range(8):
        wanted = baseline[rank]
        for start, stop in gaps:
            wanted[start:stop] = result[start:stop, rank : rank + 1]
        assert torch.equal(arena.tensor(f"target/{rank}/5/cached_k"), wanted)


def test_native_block_service_preserves_each_prompt_and_all_rank_receipts(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    import kvt_vllm.inkling_fixed_blocks_timing as module
    from kvt_vllm.inkling_transfer import digest

    jobs = [dict(artifact="first", input_ids=[1, 2, 3]), dict(artifact="second", input_ids=[1, 8, 9, 2])]
    source = {j["artifact"]: j for j in jobs}
    opened = []

    class Arena:
        def __init__(self, path):
            self.config = dict(
                source=dict(identity={"model": "Small"}), prefix_sha256=digest(source[path.name]["input_ids"])
            )
            self.closed = False
            opened.append(self)

        def ready(self, role, rank):
            assert role == "source"
            return dict(rank=rank)

        def close(self):
            self.closed = True

    def generate(prompts, params, use_tqdm):
        assert not use_tqdm and len(prompts) == len(params) == 2
        for j, p, param in zip(jobs, prompts, params, strict=True):
            assert p["prompt_token_ids"] == j["input_ids"]
            assert param.max_tokens == 1 and param.ignore_eos and not param.detokenize
            assert param.extra_args["kv_transfer_params"]["inkling_artifact"] == j["artifact"]
        return [
            SimpleNamespace(
                prompt_token_ids=j["input_ids"],
                finished=True,
                outputs=[SimpleNamespace(token_ids=[7])],
                request_id=j["artifact"],
            )
            for j in jobs
        ]

    monkeypatch.setattr(module, "DeviceArena", Arena)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **kw: SimpleNamespace(**kw)))
    monkeypatch.setitem(sys.modules, "vllm.inputs", SimpleNamespace(TokensPrompt=lambda **kw: kw))
    service = module.Service.__new__(module.Service)
    service.role, service.root = "small", tmp_path
    service.metadata = dict(deployment_sha256="frozen")
    service.info = dict(identity={"model": "Small"})
    service.llm = SimpleNamespace(generate=generate)
    result = service.request("/blocks-capture", dict(deployment_sha256="frozen", blocks=jobs), None)
    assert result["batch"] == 2 and all(a.closed for a in opened)
    assert all([r["rank"] for r in block["rank_receipts"]] == list(range(8)) for block in result["blocks"])


def test_driver_runs_native_and_both_block_arms_with_fresh_requests(monkeypatch, tmp_path):
    import json
    import os
    from types import SimpleNamespace

    from kvt_vllm import inkling_pilot as pilot
    from kvt_vllm.inkling_transfer import digest
    from scripts import inkling_fixed_blocks_timing as runner

    ids = list(range(101))
    boundary = dict(
        input_ids=ids,
        input_ids_sha256=digest(ids),
        native_head_tokens=12,
        mapped_context_tokens=88,
        native_suffix_tokens=1,
    )
    plan = pilot.freeze_plan(dict(kind="latency", items=[pilot._job("fixture", boundary, dict(max_tokens=1))]))
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "index.json").write_text("{}")
    directory = tmp_path / "store"
    for role in ("mini", "small"):
        (directory / role).mkdir(parents=True)
    arenas, requests, calls = {}, [], []

    class Arena:
        def __init__(self, path, source_ids):
            self.directory = path
            path.mkdir(parents=True)
            self.config = dict(length=len(source_ids))
            self.published = []
            arenas[path.name] = self

        @classmethod
        def from_deployments(cls, path, mini, small, source_ids):
            return cls(path, source_ids)

        def claim(self, role, rank):
            assert role == "target"

        def publish(self, role, rank, request):
            assert role == "target"
            self.published.append(rank)

        def close(self):
            assert self.directory.exists()

    class Client:
        def __init__(self, port):
            self.role = "mini" if port == 1 else "small"
            self.metadata = dict(
                hostname=os.uname().nodename,
                scope=runner.SCOPE,
                implementation_sha256="frozen",
                settings=dict(enable_prefix_caching=False, max_num_batched_tokens=8192 if port == 1 else 2048),
            )

        def call(self, route, body):
            calls.append((self.role, route))
            if route == "/capture":
                return dict(donor_step_trace=[dict(visits=6)])
            if route == "/blocks-capture":
                return dict(blocks=[dict(input_ids_sha256=digest(j["input_ids"])) for j in body["blocks"]])
            assert route == "/begin"
            return {}

        def generate(self, body, callback):
            requests.append(body)
            if "artifact" in body:
                assert arenas[body["artifact"]].published == list(range(8))
            callback([7])
            return dict(
                token_ids=[7],
                original_prompt_tokens=len(ids),
                injected_tokens=body.get("prefix_length", 0),
                load_receipts=[dict(rank=r) for r in range(8)] if "artifact" in body else [],
            )

    class Mapper:
        bytes = 32

        def __init__(self, *args):
            pass

        def apply(self, arena, partition, head, mode):
            assert mode == "half" and head == 12
            return dict(global_maps=16)

    monkeypatch.setattr(runner, "Client", Client)
    monkeypatch.setattr(runner, "GlobalMaps", Mapper)
    monkeypatch.setattr(runner, "DeviceArena", Arena)
    monkeypatch.setattr(runner, "capture_arena", lambda path, meta, ids: Arena(path, ids))
    monkeypatch.setattr(runner, "overlay_block", lambda *args: None)
    monkeypatch.setattr(runner, "implementation_digest", lambda: "frozen")
    monkeypatch.setattr(runner.POOL, "clear", lambda: None)
    args = SimpleNamespace(
        native_batch=1,
        threads=1,
        mini_port=1,
        small_port=2,
        plan=plan_file,
        output=tmp_path / "output",
        checkpoint=checkpoint,
        map_device="cpu",
        batch_rows=8192,
        modes=["native-small", "all-native", "half"],
        directory=directory,
        reference=None,
        export=False,
        allow_mismatch=False,
    )
    runner.run(args)
    summary = json.loads((args.output / "summary.json").read_text())
    assert summary["complete"] and len(summary["rows"]) == 3
    assert all(row["status"] == "ok" and row["ttft_ms"] > 0 for row in summary["rows"])
    assert len({r["nonce"] for r in requests}) == 3
    assert calls.count(("mini", "/capture")) == 1
    assert summary["rows"][-1]["mini_capture_ms"] >= 0
    assert not list((directory / "mini").iterdir()) and not list((directory / "small").iterdir())
