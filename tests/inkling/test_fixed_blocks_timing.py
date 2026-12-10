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
