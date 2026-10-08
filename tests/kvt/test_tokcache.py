"""CPU exactness tests for the persistent token-count cache (kvt/tokcache.py).

Cached selection must return exactly the docs (ids/content and token arrays) of the original path, for real
preset specs (scan windows, oversampling, draw lengths, namespaces, the -x pool, dedupe) and for the learned
stages' ``disjoint_docs`` draws; store keys must not change.
"""

import itertools
import sys
import threading
import time
import types
import zlib
from dataclasses import replace

import pytest

N_ROWS = 170_000          # > the 160k primary window of the 16k/32k presets
POOL = "rows250k-251k"


def _length(i: int) -> int:
    if i % 1000 == 0:
        return 33_000      # >= 32k (and 16k)
    if i % 1000 == 500:
        return 17_000      # >= 16k
    if i % 1000 == 250:
        return 9_000       # >= 8k
    if i % 100 == 7:
        return 4_200       # >= 4k
    if i % 20 in (1, 2, 3):
        return 1_030       # >= 1k
    return 10


def _row(i: int) -> dict:
    # (real FineWeb has no blank rows in [0, 160k): presets whose count == scan_limit need every row a candidate)
    if i >= 160_000 and i % 997 == 0:
        return {"id": f"u{i}", "text": None}                     # not a string -> skipped
    if i >= 160_000 and i % 991 == 0:
        return {"id": f"u{i}", "text": "   "}                    # empty after strip -> skipped
    j = i - 1 if i % 1000 == 999 else i                          # duplicate content of the previous row
    return {"id": f"u{i}" if i % 7 else None, "text": f" d{j} {_length(j)} tail "}


class _LenTok:
    """Token ids derived from the doc name (first word); length = second word. Cacheable via kvt_cache_id."""

    kvt_cache_id = "lentok-v1"

    def __init__(self, scale: float = 1.0):
        self.scale = scale
        self.calls = 0

    def encode(self, text, add_special_tokens=False):
        self.calls += 1
        head, n = text.split()[:2]
        seed = zlib.crc32(head.encode())
        return list(range(seed, seed + int(int(n) * self.scale)))

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self.encode(text)}


def _pool_rows():
    rows = []
    for i in range(1000):
        n = 33_000 if i % 5 == 0 else 500
        rows.append({"id": f"x{i}", "text": f"x{i} {n} " + "." * 2100})
    rows[15] = {"id": "dup2", "text": _row(1000)["text"]}  # exact dup of an eligible primary doc -> skipped
    return rows


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("KVT_TOKCACHE_DIR", str(tmp_path / "tokcache"))
    loads = []

    def load_dataset(*a, **k):
        loads.append(k)
        return (_row(i) for i in range(N_ROWS))

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))
    from kvt import fineweb_long, tokcache

    monkeypatch.setattr(tokcache, "_LOADED", {})
    stream = itertools.chain(({"id": None, "text": ""} for _ in range(250_000)), _pool_rows())
    fineweb_long.build(POOL, min_chars=2048, stream=stream, log=lambda m: None)
    return tmp_path, loads


def _both(fn, monkeypatch, tmp_path):
    """fn() without the cache, then with it (cold build), then again (warm)."""
    monkeypatch.setenv("KVT_TOKCACHE_DIR", "off")
    ref = fn()
    monkeypatch.setenv("KVT_TOKCACHE_DIR", str(tmp_path / "tokcache"))
    return ref, fn(), fn()


def _spec(name):
    from kvt.calibration import CALIBRATIONS

    spec = CALIBRATIONS[name]
    return replace(spec, extra_pool=POOL) if spec.extra_pool else spec


PRESETS = ["fineweb-1k", "fineweb-4k-n200", "fineweb-16k-s16", "fineweb-16k-s16-n200", "fineweb-16k-s16-ns2",
           "fineweb-16k-s16-t4", "fineweb-32k-s16-x", "fineweb-32k-s16-n200-x"]


@pytest.mark.parametrize("name", PRESETS)
def test_cached_selection_identical(env, monkeypatch, name):
    from kvt.calibration import select_calibration_tokens
    from kvt.data import token_sha256

    tmp_path, loads = env
    tok = _LenTok()
    spec = _spec(name)
    ref, cold, warm = _both(lambda: select_calibration_tokens(spec, tok), monkeypatch, tmp_path)
    assert cold == ref and warm == ref
    assert [token_sha256(d) for d in warm[0] + warm[1]] == [token_sha256(d) for d in ref[0] + ref[1]]
    assert len(ref[0]) == spec.train_sequences and len(ref[1]) == spec.selection_prompts
    if name == "fineweb-32k-s16-n200-x":  # the -x pool tier is really exercised (primary has 160 docs >= 32k)
        pool_seeds = {zlib.crc32(f"x{i}".encode()) for i in range(0, 1000, 5)}
        assert sum(d[0] in pool_seeds for d in ref[0] + ref[1]) == 206 - 160
        assert sum(d[0] == zlib.crc32(b"d1000") for d in ref[0] + ref[1]) == 1  # pool dup skipped
    # a warm call neither streams the dataset nor tokenizes (counts + per-doc ids cached)
    n_loads, tok.calls = len(loads), 0
    assert select_calibration_tokens(spec, tok) == ref
    assert len(loads) == n_loads
    assert tok.calls == 0


def test_cached_dedupe_identical(env, monkeypatch):
    from kvt.calibration import CalibrationSpec, select_calibration_tokens

    tmp_path, _ = env
    tok = _LenTok()
    spec = CalibrationSpec(train_sequences=30, selection_prompts=5, sequence_length=1024, capture_stride=4, dedupe=True, scan_limit=N_ROWS)  # + blank rows
    ref, cold, warm = _both(lambda: select_calibration_tokens(spec, tok), monkeypatch, tmp_path)
    assert cold == ref and warm == ref


@pytest.mark.parametrize("name,kw", [
    ("fineweb-1k", dict(length=1024, n_train=200, n_heldout=10)),                        # HeteroFold cal docs
    ("fineweb-16k-s16", dict(length=4096, n_train=100, n_heldout=10, draw_length=8192)),  # KVLingo -D8k-L4k
    ("fineweb-16k-s16-n200", dict(length=16384, n_train=30, n_heldout=6)),
    ("fineweb-32k-s16-n200-x", dict(length=32768, n_train=20, n_heldout=6)),             # base + draw via -x
])
def test_cached_disjoint_docs_identical(env, monkeypatch, name, kw):
    from kvt.calibration import disjoint_docs
    from kvt.registry import FINEWEB

    tmp_path, _ = env
    tok = _LenTok()
    spec = _spec(name)
    fn = lambda: disjoint_docs(spec, tok, dataset=FINEWEB, heldout_first=True, **kw)  # noqa: E731
    ref, cold, warm = _both(fn, monkeypatch, tmp_path)
    assert cold == ref and warm == ref
    assert len(ref[0]) == kw["n_train"] and len(ref[1]) == kw["n_heldout"]


def test_errors_identical(env, monkeypatch):
    from kvt.calibration import select_calibration_tokens

    tmp_path, _ = env
    tok = _LenTok()
    spec = replace(_spec("fineweb-32k-s16-n200-x"), extra_pool="", train_sequences=400)  # primary alone: 120
    errs = []
    for d in ("off", str(tmp_path / "tokcache")):
        monkeypatch.setenv("KVT_TOKCACHE_DIR", d)
        with pytest.raises(ValueError) as e:
            select_calibration_tokens(spec, tok)
        errs.append(str(e.value))
    assert errs[0] == errs[1] and "raise scan_limit" in errs[0]


def test_inconsistent_counts_fall_back(env, monkeypatch):
    """Corrupted cached counts (every doc claimed eligible): a returned doc that does not reach the length is
    detected and the original path runs -> identical result."""
    from kvt import tokcache
    from kvt.calibration import select_calibration_tokens

    tmp_path, _ = env
    spec = _spec("fineweb-16k-s16")
    tok = _LenTok()
    ref, cold, _ = _both(lambda: select_calibration_tokens(spec, tok), monkeypatch, tmp_path)
    (entry,) = [e for _, _, e in tokcache._LOADED.values() if e.meta["kind"] == "dataset"]
    entry.ntok[:] = [10**9] * len(entry.ntok)
    assert select_calibration_tokens(spec, tok) == ref == cold


def test_uncacheable_tokenizer_writes_nothing(env, monkeypatch):
    from kvt.calibration import select_calibration_tokens

    tmp_path, _ = env

    class Plain(_LenTok):
        kvt_cache_id = None

    select_calibration_tokens(_spec("fineweb-1k"), Plain())
    assert not (tmp_path / "tokcache").exists()


def test_store_keys_unchanged():
    from kvt.calibration import CALIBRATIONS

    expected = {"fineweb-1k": "dcd8e69dec64", "fineweb-16k": "4a1b6e9ae820", "fineweb-16k-s16": "a8a207ad3331",
                "fineweb-16k-s16-n200": "22bdb777d035", "fineweb-16k-s16-n400": "9ad93951a049",
                "fineweb-16k-s16-t4-sel6": "eb52b1620d50"}
    assert {n: CALIBRATIONS[n].key() for n in expected} == expected


def test_one_builder_under_concurrency(tmp_path, monkeypatch):
    """Concurrent workers: exactly one builds an entry, the others wait for it and load the same file."""
    from kvt import tokcache
    from kvt.registry import DatasetPin

    monkeypatch.setenv("KVT_TOKCACHE_DIR", str(tmp_path))
    monkeypatch.setattr(tokcache, "_LOADED", {})
    pin = DatasetPin(dataset_id="toy/ds", name=None, split="train", revision="r1", text_key="text", id_key="id")
    calls = []

    def loader(*a, **k):
        calls.append(1)
        time.sleep(0.5)
        return iter([{"id": str(i), "text": f"d{i} {i % 50}"} for i in range(300)])

    out = []
    threads = [threading.Thread(target=lambda: out.append(
        tokcache.dataset_entry(pin, _LenTok(), max_rows=300, dataset_loader=loader))) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1 and len(out) == 4
    assert all(e.ntok == [i % 50 for i in range(300)] and e.meta["exhausted"] for e in out)
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_backend_counts_match_real_tokenizer(monkeypatch):
    """Parallel backend counting == the caller's HF tokenizer (skipped without a local Qwen3 tokenizer)."""
    try:
        from transformers import AutoTokenizer

        from kvt.registry import resolve

        pin = resolve("1.7B")
        tok = AutoTokenizer.from_pretrained(pin.model_id, revision=pin.revision, local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no local Qwen3 tokenizer: {exc}")
    from kvt import tokcache
    from kvt.data import _encode

    texts = [f"Doc {i}: " + "héllo wörld, the quick  brown\nfox — 数字 %d " % i * (i % 37 + 1) + "  x"
             for i in range(400)]
    monkeypatch.setenv("KVT_TOKCACHE_PROCS", "2")
    assert tokcache.count_tokens(texts, tok) == [len(_encode(tok, t, add_special_tokens=False)) for t in texts]
    assert tokcache.tokenizer_id(tok) and tokcache.tokenizer_id(tok) == tokcache.tokenizer_id(tok)


def test_learn_args_parsing():
    from kvt.tokcache import _learn_args

    line = ("job\t3600\tuv run -q --project research/kv-transfer python tools/x.py require a && uv run -q "
            "--project research/kv-transfer python -m kvt learn --prefill 1.7B --decode 4B --map-method "
            "ridge_distill --calibration fineweb-1k-kv-r4-d200 --distill-docs 200 && echo done")
    assert _learn_args(line) == ["learn", "--prefill", "1.7B", "--decode", "4B", "--map-method", "ridge_distill",
                                 "--calibration", "fineweb-1k-kv-r4-d200", "--distill-docs", "200"]
    assert _learn_args("uv run python -m kvt evaluate-benchmark --calibration fineweb-1k") is None


@pytest.mark.parametrize("job,draw", [
    ("--map-method ridge_distill --calibration fineweb-16k-s16-kv-r16-d100 --distill-docs 100 "
     "--distill-seq-len 4096 --distill-draw-len 8192",
     dict(length=4096, n_train=100, n_heldout=25, draw_length=8192)),
    ("--map-method heterofold --calibration fineweb-1k-hf-d200 --attn-cal-train 200 --attn-cal-heldout 10",
     dict(length=1024, n_train=200, n_heldout=10)),
])
def test_warm_learn_then_fit_tokenizes_nothing(env, monkeypatch, job, draw):
    """`python -m kvt.tokcache warm --learn ...` fills everything the fit's selection + learned-stage draw needs."""
    import shlex

    from kvt import tokcache
    from kvt.calibration import CALIBRATIONS, disjoint_docs, select_calibration_tokens
    from kvt.registry import FINEWEB

    tok = _LenTok()
    monkeypatch.setattr(tokcache, "_tokenizer_for", lambda model: tok)
    assert tokcache.main(["warm", "--learn", "--prefill 1.7B --decode 4B " + job]) == 0
    spec = CALIBRATIONS[shlex.split(job)[3]]
    tok.calls = 0
    select_calibration_tokens(spec, tok)
    got = disjoint_docs(spec, tok, dataset=FINEWEB, heldout_first=True, **draw)
    assert tok.calls == 0
    monkeypatch.setenv("KVT_TOKCACHE_DIR", "off")
    assert disjoint_docs(spec, tok, dataset=FINEWEB, heldout_first=True, **draw) == got
