"""kvt.reason.generate (continuous batching over a ring StaticCache, per-item RNG) and kvt.arm prefix reuse.

CPU float32, tiny random Qwen3: every item's tokens equal a plain batch-1 DynamicCache decode with the same per-item
stream, whatever the number of slots, the job order or the cache length (ring wrap-around, aligned or not)."""

import pytest

torch = pytest.importorskip("torch")

from kvt import arm as arm_mod  # noqa: E402
from kvt import reason as R  # noqa: E402


def _model(seed=0):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096)
    cfg._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(cfg).eval()


PROMPTS = [[3, 14, 15, 92, 65, 35], [8, 97 - 1, 7], [2, 71, 82, 81, 82, 84, 59, 4, 52], [1, 1, 2, 3, 5, 8, 13, 21, 34, 55],
           [42, 43]]


def _start(model, p):
    res = arm_mod.run_native(model, torch.tensor([p]))
    return res.logits[0], res.cache


def _reference(model, p, *, seed, budget, stop_ids, greedy):
    """Batch 1, DynamicCache, the model's own attention: the definition of one item's generation."""
    from kvt.cache_adapter import create_dynamic_cache

    job = R.GenJob(key=None, seed=seed, length=len(p), budget=budget, start=lambda: None)
    row = R._Row(job, None if greedy else R._uniforms(seed, budget))
    lg, c = _start(model, p)
    cache = create_dynamic_cache(c)
    while True:
        u = None if greedy else torch.tensor([row.u[len(row.out)]])
        t = int(R._pick(lg.reshape(1, -1), u)[0, 0])
        if row.push(t, stop_ids):
            return row.out, row.finished
        n = len(p) + len(row.out) - 1
        with torch.inference_mode():
            o = model(input_ids=torch.tensor([[t]]), past_key_values=cache, position_ids=torch.tensor([[n]]),
                      cache_position=torch.tensor([n]), use_cache=True)
        cache, lg = o.past_key_values, o.logits[0, -1]


def _run(model, order, *, slots, cache_len, budget, stop_ids, greedy):
    got = {}
    jobs = [R.GenJob(key=i, seed=R.item_seed(0, f"it{i}"), length=len(PROMPTS[i]), budget=budget,
                     start=lambda p=PROMPTS[i]: _start(model, p)) for i in order]
    st = R.generate(model, jobs, slots=slots, cache_len=cache_len, stop_ids=stop_ids, greedy=greedy,
                    on_done=lambda job, g, fin: got.__setitem__(job.key, (list(g), fin)))
    assert st["jobs"] == len(order)
    return got


@pytest.mark.parametrize("greedy,budget,stop", [(False, 24, {5, 17}), (True, 300, set())])
def test_items_independent_of_slots_order_and_ring(greedy, budget, stop):
    model = _model()
    ref = {i: _reference(model, p, seed=R.item_seed(0, f"it{i}"), budget=budget, stop_ids=stop, greedy=greedy)
           for i, p in enumerate(PROMPTS)}
    tight = max(map(len, PROMPTS)) + budget  # the smallest legal ring: refilled rows wrap around it
    for slots, order, T in [(1, [0, 1, 2, 3, 4], tight), (2, [4, 3, 2, 1, 0], tight + 5),
                            (3, [2, 0, 4, 1, 3], R.cache_len(max(map(len, PROMPTS)), budget)), (8, [1, 3, 0, 2, 4], tight)]:
        got = _run(model, order, slots=slots, cache_len=T, budget=budget, stop_ids=stop, greedy=greedy)
        assert got == ref, (slots, order, T)
    if greedy:  # the random tiny model degenerates: the loop detector must have stopped some rows early
        assert any(not fin and len(g) < budget and R.is_looping(g) for g, fin in ref.values())
    else:
        assert any(fin for _g, fin in ref.values()) and any(not fin for _g, fin in ref.values())


def test_cache_too_short_is_refused():
    model = _model()
    with pytest.raises(ValueError, match="exceed the cache"):
        _run(model, [0], slots=1, cache_len=len(PROMPTS[0]) + 3, budget=4, stop_ids=set(), greedy=True)


def test_pick_is_the_top_k_top_p_distribution():
    """Inverse CDF on an evenly spaced grid of u reproduces the temperature/top-k/top-p probabilities exactly."""
    torch.manual_seed(1)
    logits = torch.randn(1, 50) * 3
    sp = R.SAMPLING
    top = torch.topk(logits / sp["temperature"], sp["top_k"])
    p = torch.softmax(top.values, -1)
    p = p * (torch.cumsum(p, -1) - p < sp["top_p"])
    p = p / p.sum()
    n = 20000
    u = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    picks = R._pick(logits.expand(n, -1), u)[:, 0]
    freq = torch.stack([(picks == t).double().mean() for t in top.indices[0]])
    assert torch.allclose(freq, p[0].double(), atol=2 / n)


def test_item_seed_depends_on_item_and_salt_only():
    assert R.item_seed(0, "a") == R.item_seed(0, "a")
    assert len({R.item_seed(0, "a"), R.item_seed(1, "a"), R.item_seed(0, "b"), R.item_seed(0, "a", "retry")}) == 4
    assert R.cache_len(100, 28) == 128 and R.cache_len(100, 29) == 192


def test_prefix_reuse_is_exact():
    """A document's prefix cache (native or bridged) serves several questions: same logits and cache as computing the
    prefix afresh for each (run_bridged = bridged_prefix_cache + run_on_prefix)."""
    a, b = _model(0), _model(1)
    doc, tails = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]]), [torch.tensor([[7, 8]]), torch.tensor([[11, 12, 13]])]
    shared_n = arm_mod.native_prefix_cache(b, doc)
    shared_x = arm_mod.bridged_prefix_cache(a, b, None, doc, bridge="direct", source_rope=None, target_rope=None)
    for tail in tails:
        full = torch.cat([doc, tail], 1)
        for got, want in [(arm_mod.run_on_prefix(b, tail, shared_n), arm_mod.run_on_prefix(b, tail, arm_mod.native_prefix_cache(b, doc))),
                          (arm_mod.run_on_prefix(b, tail, shared_x),
                           arm_mod.run_bridged(a, b, None, full, bridge="direct", source_rope=None, target_rope=None,
                                               prefix_len=doc.shape[1]))]:
            assert torch.equal(got.logits, want.logits)
            assert all(torch.equal(x, y) for (k1, v1), (k2, v2) in zip(got.cache, want.cache) for x, y in ((k1, k2), (v1, v2)))
    # the native split (prefix, then the tail on top) is the single full forward up to float rounding
    one = arm_mod.run_native(b, torch.cat([doc, tails[0]], 1))
    assert torch.allclose(arm_mod.run_on_prefix(b, tails[0], shared_n).logits, one.logits, atol=1e-5)


# ------------------------------------------------------------------------------------------------ run(): extend only
class _Tok:
    """Character-level stand-in for the Qwen3 tokenizer (ids 3..96; 1 = <|im_end|>, 2 = <|endoftext|>)."""

    def encode(self, text, add_special_tokens=False):
        return [3 + ord(c) % 94 for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join({1: "<|im_end|>", 2: "<|endoftext|>"}.get(i, chr(65 + i % 26)) for i in ids)

    def convert_tokens_to_ids(self, t):
        return {"<|im_end|>": 1, "<|endoftext|>": 2}[t]


@pytest.fixture
def tiny_run(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace

    from kvt import registry

    model = _model()
    monkeypatch.setattr(registry, "load_model", lambda name, device, dtype: SimpleNamespace(model=model, tokenizer=_Tok()))
    monkeypatch.setattr(registry, "load_tokenizer", lambda name: _Tok())
    monkeypatch.setenv("KVT_REASON_ROOT", str(tmp_path))
    items = [R.ReasonItem(id=f"q{i}", context=f"doc {i // 3} text", question=f"question {i}?", answer="A")
             for i in range(6)]
    R.REASON_BENCHES["t_gen"] = R.ReasonBench(name="t_gen", load=lambda: items, extract=lambda t: t[-1:] or None,
                                              check=lambda p, it: p == it.answer, max_new=8)

    def go(**kw):
        return R.run("t_gen", "1.7B", "8B", ["B"], batch=2, seed=0, device="cpu", dtype="float32", compiled=False,
                     gpu_gb=1.0, show=0, **kw)

    def files():
        out = {}
        for p in sorted(tmp_path.rglob("*.jsonl")):
            lines = p.read_text().splitlines()
            st = json.loads(lines[0])["settings"]
            out["retry" if "retry_of_max_new" in st else st["max_new"]] = (p, [json.loads(x) for x in lines[1:]])
        return out

    yield go, files
    R.REASON_BENCHES.pop("t_gen", None)


def test_run_extends_existing_rows_and_retries_in_one_call(tiny_run):
    import json

    go, files = tiny_run
    go(examples=2, max_new=4)
    path, rows = files()[4]
    # pretend the two rows were written by the former static-batch sampler
    old = path.read_text().splitlines()
    path.write_text("\n".join([old[0]] + [json.dumps({**json.loads(x), "sampler_was": "static"}) for x in old[1:]]) + "\n")
    before = path.read_bytes()
    slots, gen = [], R.generate
    R.generate = lambda *a, **kw: (slots.append(kw["slots"]), gen(*a, **kw))[1]
    try:
        go(examples=6, max_new=8, retry_oob_from=4)  # first pass for the 4 missing items, then the retry, one process
    finally:
        R.generate = gen
    fs = files()
    path4, rows4 = fs[4]
    assert path4 == path and path.read_bytes().startswith(before)  # old rows byte-identical, new ones appended
    assert sorted(r["id"] for r in rows4) == [f"q{i}" for i in range(6)]
    assert all(r.get("sampler") == R.SAMPLER for r in rows4[2:])
    oob = {r["id"] for r in rows4 if r["outcome"] == "out_of_budget"}
    _p, retry = fs["retry"]
    assert {r["id"] for r in retry} == oob and all(r["max_new"] == 8 and r["sampler"] == R.SAMPLER for r in retry)
    assert slots == [2, min(2, len(oob))]  # never more slots than items to run; the key keeps --batch 2
    assert all(json.loads(p.open().readline())["settings"].get("batch", 2) == 2 for p, _ in fs.values())
    again = path.read_bytes()
    go(examples=6, max_new=8, retry_oob_from=4)  # nothing left to do: no file changes
    assert path.read_bytes() == again and len(files()["retry"][1]) == len(oob)


# ------------------------------------------------------------------------------------- native sink (1018 diagnostic)
def test_with_native_sink_is_exact_receiver_kv_at_the_sink_only():
    """Position 0 of the anchored cache = B's own K/V (a 1-token B prefill == B's full prefill there, by causality);
    every later position is the bridged cache unchanged."""
    a, b = _model(0), _model(1)
    doc = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]])
    bridged = arm_mod.bridged_prefix_cache(a, b, None, doc, bridge="direct", source_rope=None, target_rope=None)
    full_b = arm_mod.native_prefix_cache(b, doc)
    for s in (1, 3):
        got = arm_mod.with_native_sink(b, bridged, doc, s)
        assert len(got) == len(bridged)
        for (gk, gv), (bk, bv), (nk, nv) in zip(got, bridged, full_b):
            assert gk.shape == bk.shape and gv.shape == bv.shape
            assert torch.allclose(gk[:, :, :s], nk[:, :, :s], atol=1e-6) and torch.allclose(gv[:, :, :s], nv[:, :, :s], atol=1e-6)
            assert torch.equal(gk[:, :, s:], bk[:, :, s:]) and torch.equal(gv[:, :, s:], bv[:, :, s:])
            assert not torch.allclose(bk[:, :, :s], nk[:, :, :s])  # the two models differ (the test can fail)
    assert arm_mod.with_native_sink(b, bridged, doc, 0) is bridged


def test_run_native_sink_transfer_arm_own_key_and_items_from(monkeypatch, tmp_path):
    """kvt.reason --native-sink: the transfer arm's prefix cache has B's K/V at position 0 and A's (bridged) after it;
    the rows go to their own result set (settings native_sink); --items-from runs only items [N, examples)."""
    import json
    from types import SimpleNamespace

    from kvt import mapper, registry

    models = {"1.7B": _model(0), "8B": _model(1)}
    monkeypatch.setattr(registry, "load_model",
                        lambda name, device, dtype: SimpleNamespace(model=models[name], tokenizer=_Tok()))
    monkeypatch.setattr(registry, "load_tokenizer", lambda name: _Tok())
    monkeypatch.setattr(mapper, "load_mapper_artifact", lambda path, device: SimpleNamespace(digest=lambda: "d0", metadata={}))
    orig = arm_mod.bridged_prefix_cache
    monkeypatch.setattr(arm_mod, "bridged_prefix_cache", lambda pm, gm, art, t, **kw: orig(
        pm, gm, None, t, bridge="direct", source_rope=None, target_rope=None))
    seen, run_on = [], arm_mod.run_on_prefix
    monkeypatch.setattr(arm_mod, "run_on_prefix", lambda gm, tail, c, **kw: (seen.append(c), run_on(gm, tail, c, **kw))[1])
    monkeypatch.setenv("KVT_REASON_ROOT", str(tmp_path))
    monkeypatch.setenv("KVT_REASON_MAPPER_ROOT", str(tmp_path / "maps"))
    items = [R.ReasonItem(id=f"q{i}", context=f"doc {i // 3} text", question=f"question {i}?", answer="A")
             for i in range(6)]
    R.REASON_BENCHES["t_sink"] = R.ReasonBench(name="t_sink", load=lambda: items, extract=lambda t: t[-1:] or None,
                                               check=lambda p, it: p == it.answer, max_new=4)
    try:
        for sink in (0, 1):
            seen.clear()
            R.run("t_sink", "1.7B", "8B", ["A->B@file:stub"], examples=6, items_from=3, batch=2, seed=0, device="cpu",
                  dtype="float32", compiled=False, gpu_gb=1.0, show=0, max_new=4, native_sink=sink)
            assert seen
            for c in seen:  # every prefix cache handed to B: position 0 native iff sink, the rest A's (direct bridge)
                L = c[0][0].shape[2]
                ids = torch.tensor([R.build_ids(_Tok(), items[3], thinking=True)[0][:L]])
                na, nb = arm_mod.native_prefix_cache(models["1.7B"], ids), arm_mod.native_prefix_cache(models["8B"], ids)
                for (k, v), (ak, av), (bk, bv) in zip(c, na, nb):
                    ref_k, ref_v = (bk, bv) if sink else (ak, av)
                    assert torch.allclose(k[:, :, :1], ref_k[:, :, :1], atol=1e-6) and torch.allclose(v[:, :, :1], ref_v[:, :, :1], atol=1e-6)
                    assert torch.allclose(k[:, :, 1:], ak[:, :, 1:], atol=1e-6)
        files = {}
        for p in tmp_path.rglob("*.jsonl"):
            lines = p.read_text().splitlines()
            files[json.loads(lines[0])["settings"].get("native_sink", 0)] = [json.loads(x)["id"] for x in lines[1:]]
        assert set(files) == {0, 1} and all(sorted(v) == ["q3", "q4", "q5"] for v in files.values())
    finally:
        R.REASON_BENCHES.pop("t_sink", None)
