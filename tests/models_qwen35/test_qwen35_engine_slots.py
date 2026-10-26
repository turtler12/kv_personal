"""Fixed-state slot sizing on a Qwen3.5 hybrid receiver (``kvt.engine.padded.kv_budget_bytes``): a built document
prefix holds its decode-state-sized cache (attention K / V per token, one row's DeltaNet state), not every capture
slot, and a mapped build holds the source's streamed cache, so a long prefix leaves room for many slots; rows of
mixed lengths in one wide bucket (masked steps) equal the width-1 path."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("transformers")

from kvt.engine import padded  # noqa: E402
from kvt.evals.arms import BUILD_RANGE, MappedPrefix, NativePrefix  # noqa: E402
from kvt.gen.base import GenRequest, GenResult  # noqa: E402

from tests.models_qwen35.q35_tiny import tiny_adapter  # noqa: E402
from tests.models_qwen35.test_qwen35_chunked_prefix import _random_map  # noqa: E402

LETTERS = [3, 5, 7, 11]


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    root = tmp_path_factory.mktemp("q35slots")
    src = tiny_adapter(root, blocks=2, hidden=48, seed=1, name="tiny-q35-src")
    tgt = tiny_adapter(root, blocks=2, hidden=48, seed=2, name="tiny-q35-tgt")
    tgt.record_inputs = False   # what kvt.evals.run sets on hybrid decoders
    return src, tgt, _random_map(src, tgt)


def _ids(n: int, seed: int) -> tuple[int, ...]:
    return tuple(torch.randint(16, 97, (n,), generator=torch.Generator().manual_seed(seed)).tolist())


def _req(rid: str, prompt: tuple[int, ...], max_new: int, prefix: object = None) -> GenRequest:
    return GenRequest(row_id=rid, prompt_ids=prompt, messages=None, thinking=False, max_new=max_new, sampling=None,
                      seed=0, stop_ids=frozenset(), prefix=prefix)   # type: ignore[arg-type]


def test_held_prefix_is_the_decode_state(pair, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    src, tgt, slot_map = pair
    n = 20_000
    per_token, per_slot = tgt.decode_bytes()
    bpt = tgt.cache.bytes_per_token()
    assert padded.prefix_bytes(tgt, n) == n * per_token + per_slot
    with monkeypatch.context() as mp:
        mp.setattr(tgt, "record_inputs", True)          # a recording prefill keeps every DeltaNet input
        assert padded.prefix_bytes(tgt, n) == n * per_token + per_slot + n * bpt
    with monkeypatch.context() as mp:
        mp.setattr(tgt, "from_slot_stream", None)       # a joined build holds the mapped slots too
        assert padded.prefix_bytes(tgt, n) == n * per_token + per_slot + n * bpt
    s_token, s_slot = src.decode_bytes()
    pre = MappedPrefix("doc", _ids(n, 1), source=src, slot_map=slot_map, map_dtype="fp32", head=())
    work = pre.build_range(tgt) * pre.range_bytes(tgt)            # one build range's working set
    assert pre.build_range(tgt) == min(n, BUILD_RANGE)
    assert pre.build_bytes(tgt) == {torch.device("cpu"): n * s_token + s_slot + work}
    assert n * s_token + s_slot < n * src.capture_bytes()[0]

    # a long prefix: the old reserve (2 x every capture slot + the source's whole capture) leaves no slot
    reqs = [_req(f"r{i}", pre.ids + _ids(10, 10 + i), 8, pre) for i in range(8)]
    cap = -(-(n + 18) // padded.BUCKET_MIN) * padded.BUCKET_MIN
    row = per_token * cap + per_slot
    step = 8 * int(tgt.model.get_output_embeddings().weight.shape[0]) * (tgt.dtype.itemsize + 8)
    room = padded.prefix_bytes(tgt, n) + n * s_token + s_slot + work + 4 * row + step + (1 << 20)
    old = room - step - 2 * n * bpt - n * src.capture_bytes()[0]
    assert old < row
    monkeypatch.setattr(padded, "room", lambda d: room)
    bucket = padded.plan_buckets(reqs, bytes_per_token=per_token, slot_bytes=per_slot, slots=None,
                                 budget_bytes=lambda g: padded.kv_budget_bytes(tgt, g, padded._pow2(len(g))))[0]
    assert (bucket.slots, bucket.capacity, len(bucket.reqs)) == (4, cap, 8)


def _engine_rows(pair, monkeypatch: pytest.MonkeyPatch, slots: int | str):  # noqa: ANN001, ANN202
    """Generated ids, next-token log-probs, decode-state widths and step mask kinds of one engine run."""
    src, tgt, slot_map = pair
    mapped = MappedPrefix("doc-m", _ids(25, 1), source=src, slot_map=slot_map, map_dtype="fp32", head=())
    native = NativePrefix("doc-n", _ids(19, 2))
    reqs = ([_req(f"m{j}", mapped.ids + _ids(k, 20 + j), mx, mapped) for j, (k, mx) in enumerate(((3, 6), (9, 8)))]
            + [_req(f"n{j}", native.ids + _ids(k, 30 + j), mx, native) for j, (k, mx) in enumerate(((5, 10), (5, 7)))]
            + [_req(f"p{j}", _ids(k, 40 + j), mx) for j, (k, mx) in enumerate(((7, 9), (13, 5), (21, 8)))])
    widths: list[int] = []
    masked: list[bool] = []
    real = type(tgt).new_decode_state

    def spy(self, n_slots: int, capacity: int):  # noqa: ANN001, ANN202
        ds = real(self, n_slots, capacity)
        widths.append(n_slots)
        run = ds._run

        def counted(ids, pos, mask):  # noqa: ANN001, ANN202
            if ids.shape[1] == 1:
                masked.append(mask is not None)
            return run(ids, pos, mask)

        ds._run = counted
        return ds

    out: dict[str, GenResult] = {}
    logp: dict[str, torch.Tensor] = {}
    with monkeypatch.context() as mp:
        mp.setattr(type(tgt), "new_decode_state", spy)
        mp.setattr(padded, "room", lambda d: 1 << 32)
        eng = padded.PaddedEngine(tgt, loop=None, slots=slots, cuda_graphs=False)   # type: ignore[arg-type]
        with torch.inference_mode():
            eng.generate(reqs, lambda r: out.__setitem__(r.row_id, r), done=frozenset())
            builds = eng.stats["prefix_builds"]
            eng.next_logprobs([_req(r.row_id, r.prompt_ids, 1, r.prefix) for r in reqs], lambda r: LETTERS,
                              lambda r, x: logp.__setitem__(r.row_id, x))
    return {k: r.ids for k, r in out.items()}, logp, widths, masked, builds


def test_wide_bucket_of_mixed_lengths_equals_width_one(pair, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    ids1, logp1, widths1, masked1, builds1 = _engine_rows(pair, monkeypatch, 1)
    ids, logp, widths, masked, builds = _engine_rows(pair, monkeypatch, "auto")
    assert set(widths1) == {1} and not any(masked1)
    assert widths[0] >= 4 and any(masked)                 # one wide bucket, rows of different lengths
    assert ids == ids1
    assert logp.keys() == logp1.keys()
    for k, x in logp.items():
        assert float((x - logp1[k]).abs().max()) < 1e-5, k
    assert builds == builds1 == 2                          # each document's prefix built once
