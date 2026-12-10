import pytest
import torch

from kvt_vllm.inkling_fixed_blocks import chunks, collect_chunk, merge_global, native_work, standalone_ids, used
from kvt_vllm.inkling_training import STATES


def test_right_aligned_native_blocks_preserve_tokens_and_time_accounting():
    n, h = 4631, 12
    seq = list(range(n))
    cs = chunks(n, h)
    assert cs[0].start == h and cs[-1].stop == n
    assert all(left.stop == right.start for left, right in zip(cs[:-1], cs[1:], strict=True))
    for c in cs:
        ids = standalone_ids(seq, h, c)
        assert ids[-(c.stop - c.start) :] == seq[c.start : c.stop] and ids[:h] == seq[:h]
        assert len(ids) == h + c.stop - c.overlap_start
    for mode in ("half", "three-quarters", "quarter"):
        keep = [c for c in cs if used(c, mode)]
        assert cs[-1] in keep
        assert native_work(cs, h, mode)["native_prefill_tokens"] == sum(len(standalone_ids(seq, h, c)) for c in keep)


def test_keys_and_values_can_be_repaired_separately():
    h, n = 2, 22
    parts = chunks(n, h, block=5, overlap=1)
    source = torch.arange(n)[:, None]
    mapped = -source
    dest = torch.empty_like(source)
    for mode, name in (("half-keys", "cached_v"), ("half-values", "cached_k")):
        merge_global(dest, mapped, source, parts, h, name, mode)
        assert torch.equal(dest[:h], source[:h]) and torch.equal(dest[h:], mapped[h:])
    merge_global(dest, mapped, source, parts, h, "cached_k", "all-native")
    assert torch.equal(dest, source)
    merge_global(dest, mapped, source, parts, h, "cached_k", "half")
    for c in parts:
        assert torch.equal(dest[c.start : c.stop], (source if c.from_end % 2 == 0 else mapped)[c.start : c.stop])


def env(ids):
    n = len(ids)
    states = []
    sig = []
    for v in range(48):
        window = None if v % 6 == 5 else 5
        sig.append(dict(window=window))
        ks = 0 if window is None else max(0, n - window + 1)
        cs = max(0, n - 3)
        groups = {
            name: torch.tensor(ids[ks if name in ("cached_k", "cached_v") else cs :]).view(-1, 1) for name in STATES
        }
        states.append(dict(kv_start=ks, conv_start=cs, groups=groups))
    return dict(identity="small", snapshot=dict(states=states, signature=sig, rank=0, prefix_length=n))


@pytest.mark.parametrize("n", [4, 10, 28])
def test_all_block_control_uses_no_mini_content_even_on_partial_first_block(n):
    ids = list(range(n))
    h = 2
    target = env([-1] * n)
    exact = {(0, v, name): torch.full((n, 1), -3) for v in range(5, 48, 6) for name in ("cached_k", "cached_v")}
    parts = chunks(n, h, block=6, overlap=1)
    for c in parts:
        capture = env(standalone_ids(ids, h, c))
        collect_chunk(exact, [target], [capture], c, h, n)
    expected = env(ids)
    for i, (a, b) in enumerate(zip(target["snapshot"]["states"], expected["snapshot"]["states"], strict=True)):
        for name in STATES:
            if i % 6 == 5 and name in ("cached_k", "cached_v"):
                merge_global(
                    a["groups"][name], a["groups"][name].clone(), exact[0, i, name], parts, h, name, "all-native"
                )
            assert torch.equal(a["groups"][name], b["groups"][name])


def test_canaries_are_prepared_first_without_reordering_decode_plan():
    from scripts.inkling_fixed_blocks_dev import capture_order

    def job(uid):
        return dict(uid=uid, prefix_length=4, boundary=dict(input_ids=[1, 2, 3, 4, 5], native_head_tokens=1))

    plan = dict(items=[job(x) for x in "abcd"])
    assert [j["uid"] for j in capture_order(plan, dict(items=[job("d"), job("b")]))] == list("dbac")
    assert [j["uid"] for j in plan["items"]] == list("abcd")
    bad = job("d")
    bad["boundary"]["input_ids"][-1] = 7
    with pytest.raises(AssertionError):
        capture_order(plan, dict(items=[bad, job("b")]))
