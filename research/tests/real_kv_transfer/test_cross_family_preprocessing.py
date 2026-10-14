from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident

import pytest
import torch

from router.research.real_kv_transfer.cross_family_preprocessing import PrefixPreprocessor
from router.research.real_kv_transfer import cross_family_preprocessing as preprocessing


class Tokenizer:
    def __init__(self, width=1):
        self.width = width
        self.calls = 0
        self.hook = lambda: None

    def __call__(self, text, **kwargs):
        assert kwargs == {"add_special_tokens": False, "return_offsets_mapping": True}
        self.calls += 1
        self.hook()
        spans = [(i, min(i + self.width, len(text))) for i in range(0, len(text), self.width)]
        return {"input_ids": [sum(map(ord, text[a:b])) for a, b in spans], "offset_mapping": spans}


def session(**kwargs):
    return PrefixPreprocessor(
        Tokenizer(), Tokenizer(2), source_fingerprint="source-sha256",
        target_fingerprint="target-sha256", renderer_version="same-text-v1", **kwargs,
    )


def dense(prepared):
    return prepared.plan if isinstance(prepared.plan, torch.Tensor) else prepared.plan.to_dense()


def test_cache_hit_reuses_metadata_but_executes_source_prefill_and_isolates_mutation():
    with session() as pre:
        first, value = pre.prefill("abcdef", lambda ids: sum(ids), overlap=False)
        expected = dense(first).clone()
        first.plan.weight.zero_()
        second, other = pre.prefill("abcdef", lambda ids: sum(ids) + 1, overlap=True)
        torch.testing.assert_close(dense(second), expected)
        assert value + 1 == other
        assert pre.source_tokenizer.calls == pre.target_tokenizer.calls == 1
        assert pre.stats["hits"] == 1 and pre.stats["misses"] == 1
        assert isinstance(second.source.ids, tuple) and isinstance(second.target.offsets, tuple)


def test_overlap_is_real_and_background_never_runs_source_prefill():
    started, release = Event(), Event()
    main_thread = get_ident()
    with session() as pre:
        def target_work():
            assert get_ident() != main_thread
            started.set()
            assert release.wait(5)
        pre.target_tokenizer.hook = target_work
        def prefill(ids):
            assert get_ident() == main_thread
            assert started.wait(5)
            release.set()
            return ids
        item, value = pre.prefill("abcdef", prefill, overlap=True)
        assert item.source.ids == value
        assert pre.stats["entries"] == 1


def test_sequential_and_overlap_and_dense_have_equal_plans():
    with session() as sparse, session(alignment="dense") as ref:
        a = sparse.prepare("abcdef")
        sparse.clear()
        b, _ = sparse.prefill("abcdef", lambda ids: ids, overlap=True)
        c = ref.prepare("abcdef")
        torch.testing.assert_close(dense(a), dense(b), rtol=0, atol=0)
        torch.testing.assert_close(dense(a), dense(c), rtol=0, atol=0)
        assert a.identity != c.identity


@pytest.mark.parametrize("mode", ["dense", "sparse"])
@pytest.mark.parametrize("overlap", [False, True])
def test_unicode_byte_piece_offsets_work_through_prefill_and_cache(mode, overlap):
    class BytePieceTokenizer:
        def __call__(self, text, **kwargs):
            assert text == " Š"
            return {"input_ids": [100, 101], "offset_mapping": [(0, 2), (1, 2)]}

    with PrefixPreprocessor(
        BytePieceTokenizer(), Tokenizer(2), source_fingerprint="unicode-source",
        target_fingerprint="unicode-target", renderer_version="v1", alignment=mode,
    ) as pre:
        fresh, ids = pre.prefill(" Š", lambda ids: ids, overlap=overlap)
        assert ids == (100, 101)
        torch.testing.assert_close(dense(fresh), torch.tensor([[0.75, 0.25]]))
        hit, ids = pre.prefill(" Š", lambda ids: ids, overlap=overlap)
        assert ids == (100, 101)
        torch.testing.assert_close(dense(hit), dense(fresh), rtol=0, atol=0)
        assert pre.stats["hits"] == 1


def test_identity_distinguishes_text_fingerprints_renderer_and_mode():
    with session() as pre:
        a, b = pre.prepare("abcdef"), pre.prepare("ghijkl")
        assert a.identity != b.identity
        with PrefixPreprocessor(Tokenizer(), Tokenizer(2), source_fingerprint="changed",
                                target_fingerprint="target-sha256", renderer_version="same-text-v1") as other:
            assert a.identity != other.prepare("abcdef").identity
        with PrefixPreprocessor(Tokenizer(), Tokenizer(2), source_fingerprint="source-sha256",
                                target_fingerprint="target-sha256", renderer_version="changed") as other:
            assert a.identity != other.prepare("abcdef").identity


def test_lru_entry_byte_bounds_clear_and_closed():
    with session(max_entries=2) as pre:
        pre.prepare("ab")
        pre.prepare("cd")
        pre.prepare("ab")
        pre.prepare("ef")
        assert pre.stats["entries"] == 2
        assert pre.stats["evictions"] == 1
        pre.prepare("cd")
        assert pre.stats["misses"] == 4
        pre.clear()
        assert pre.stats["entries"] == pre.stats["payload_bytes"] == 0
    with pytest.raises(RuntimeError, match="closed"):
        pre.prepare("ab")
    pre.close()
    with session(max_bytes=1) as tiny:
        tiny.prepare("ab")
        assert tiny.stats["entries"] == 0


def test_background_failure_and_callback_failure_are_retryable():
    with session() as pre:
        def fail():
            raise ValueError("worker failed")
        pre.target_tokenizer.hook = fail
        with pytest.raises(ValueError, match="worker failed"):
            pre.prefill("ab", lambda ids: ids, overlap=True)
        assert pre.stats["entries"] == 0
        pre.target_tokenizer.hook = lambda: None
        def fail_callback(ids):
            raise LookupError("prefill failed")
        with pytest.raises(LookupError, match="prefill failed"):
            pre.prefill("ab", fail_callback, overlap=True)
        assert pre.stats["entries"] == 0
        assert pre.prepare("ab").source.ids


def test_concurrent_operations_and_close_fail_before_mutation():
    started, release = Event(), Event()
    pre = session()
    def blocked():
        started.set()
        assert release.wait(5)
    pre.target_tokenizer.hook = blocked
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(pre.prepare, "ab")
        assert started.wait(5)
        for operation in (lambda: pre.prepare("cd"), pre.clear, pre.close):
            with pytest.raises(RuntimeError, match="single-caller"):
                operation()
        release.set()
        assert future.result().source.ids
    pre.close()


def test_rejects_unsupported_alignment_and_missing_identity():
    with pytest.raises(ValueError, match="alignment"):
        session(alignment="right-edge")
    with pytest.raises(ValueError, match="fingerprint"):
        PrefixPreprocessor(Tokenizer(), Tokenizer(), source_fingerprint="", target_fingerprint="x", renderer_version="v1")


def test_byte_limit_includes_degree_bucket_index_tensors():
    with session() as pre:
        item = pre.prepare("abcdefghijkl")
        main_tensors = sum(t.numel() * t.element_size() for t in (
            item.plan.target_index, item.plan.source_index, item.plan.weight,
        ))
        old_accounting = 64 + 24 * (len(item.source.ids) + len(item.target.ids)) + main_tensors + 8 * item.plan.target_tokens
        assert pre.stats["payload_bytes"] > old_accounting
    with session(max_bytes=old_accounting + 1) as limited:
        limited.prepare("abcdefghijkl")
        assert limited.stats["entries"] == 0


@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_all_returned_plan_buffers_are_independent(mode):
    with session(alignment=mode) as pre:
        item = pre.prepare("abcdef")
        expected = dense(item).clone()
        if mode == "dense":
            item.plan.zero_()
        else:
            item.plan.target_index.zero_()
            item.plan.source_index.zero_()
            item.plan.weight.zero_()
            for bucket in item.plan._degree_buckets:
                bucket.edge_index.zero_()
                bucket.target_index.zero_()
        torch.testing.assert_close(dense(pre.prepare("abcdef")), expected, rtol=0, atol=0)


def test_target_fingerprint_invalidates():
    with session() as pre:
        expected = pre.prepare("abcdef").identity
    with PrefixPreprocessor(Tokenizer(), Tokenizer(2), source_fingerprint="source-sha256",
                            target_fingerprint="changed", renderer_version="same-text-v1") as pre:
        assert pre.prepare("abcdef").identity != expected


def test_alignment_build_overlaps_and_sequential_callback_waits(monkeypatch):
    original = preprocessing.token_overlap_plan
    entered, release, finished = Event(), Event(), Event()
    def blocking(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        plan = original(*args, **kwargs)
        finished.set()
        return plan
    monkeypatch.setattr(preprocessing, "token_overlap_plan", blocking)
    with session() as pre:
        def callback(ids):
            assert entered.wait(5) and not finished.is_set()
            release.set()
        pre.prefill("abcdef", callback, overlap=True)
        pre.clear()
        finished.clear()
        def sequential_callback(ids):
            assert finished.is_set()
        pre.prefill("abcdef", sequential_callback, overlap=False)
        assert finished.is_set()
