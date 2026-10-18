"""kvt.reason on a non-Qwen family (1018): ERNIE 4.5 dense (Ernie4_5ForCausalLM, the 0.3B source) and MoE
(Ernie4_5_MoeForCausalLM, the 21B-A3B receiver).

CPU float32, tiny random models: greedy :func:`kvt.reason.generate` (continuous batching over the ring StaticCache, the
kvt_gqa_decode attention, fewer slots than jobs so rows are refilled) equals HF ``model.generate`` greedy token for
token. Prompt ids: ``build_ids`` on the pinned ERNIE tokenizer == ``apply_chat_template`` for one user turn
(context + blank line + question); on the pinned Qwen3 tokenizer == the former Qwen3 literals (unchanged). The
tokenizer tests skip when the pinned files are not in the HF cache (ERNIE: ``$KVT_ERNIE_HUB_CACHE`` or the default
cache; run with HF_HUB_OFFLINE=1)."""

import json
import os

import pytest

torch = pytest.importorskip("torch")

from kvt import arm as arm_mod  # noqa: E402
from kvt import chat as C  # noqa: E402
from kvt import reason as R  # noqa: E402

ERNIE_ID, ERNIE_REV = "baidu/ERNIE-4.5-0.3B-PT", "b565cf6caebdb7a1eadf00100857b1ed5e044f12"


def _dense(seed=0, vocab=97):
    from transformers import Ernie4_5Config, Ernie4_5ForCausalLM

    torch.manual_seed(seed)
    cfg = Ernie4_5Config(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096)
    cfg._attn_implementation = "sdpa"
    return Ernie4_5ForCausalLM(cfg).eval()


def _moe(seed=0):
    from transformers import Ernie4_5_MoeConfig, Ernie4_5_MoeForCausalLM

    torch.manual_seed(seed)
    # no head_dim in the config (as the pinned 21B-A3B): 64 / 4 = 16; layer 0 dense, layers 1-2 MoE (8 experts, top 2)
    cfg = Ernie4_5_MoeConfig(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                             moe_intermediate_size=32, moe_k=2, moe_num_experts=8, moe_num_shared_experts=1,
                             moe_layer_start_index=1, moe_layer_end_index=2)
    cfg._attn_implementation = "sdpa"
    m = Ernie4_5_MoeForCausalLM(cfg).eval()
    with torch.no_grad():  # random routing statistics so the expert choice is not decided by ties
        for mod in m.modules():
            if hasattr(mod, "e_score_correction_bias"):
                mod.e_score_correction_bias.normal_(0, 0.02)
    return m


PROMPTS = [[3, 14, 15, 92, 65, 35], [8, 96, 7], [2 + 3, 71, 82, 81, 82, 84, 59, 4, 52], [1, 1, 2 + 1, 3, 5, 8, 13, 21, 34, 55],
           [42, 43], [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]]
BUDGETS = [12, 20, 7, 16, 25, 9]


def _start(model, p):
    res = arm_mod.run_native(model, torch.tensor([p]))
    return res.logits[0], res.cache


def _hf_greedy(model, p, budget, stop):
    """HF generate, batch 1, greedy, its own cache and attention: stops after ``stop`` (kept) or ``budget`` tokens."""
    model.generation_config.eos_token_id = sorted(stop) if stop else None
    with torch.inference_mode():
        out = model.generate(torch.tensor([p]), attention_mask=torch.ones(1, len(p), dtype=torch.long),
                             max_new_tokens=budget, do_sample=False, pad_token_id=0, eos_token_id=sorted(stop) or None)
    return out[0, len(p):].tolist()


def _kvt_greedy(model, *, slots, cache_len, stop, compiled=False):
    got = {}
    jobs = [R.GenJob(key=i, seed=0, length=len(p), budget=b, start=lambda p=p: _start(model, p))
            for i, (p, b) in enumerate(zip(PROMPTS, BUDGETS))]
    st = R.generate(model, jobs, slots=slots, cache_len=cache_len, stop_ids=stop, greedy=True, stop_loops=False,
                    compiled=compiled, on_done=lambda job, g, fin: got.__setitem__(job.key, (list(g), fin)))
    assert st["jobs"] == len(PROMPTS)
    return got


@pytest.mark.parametrize("make", [_dense, _moe], ids=["dense", "moe"])
def test_generate_equals_hf_generate(make):
    model = make()
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    # a stop token the random model actually emits (from an unconstrained run), so some rows end early
    free = {i: _hf_greedy(model, p, b, set()) for i, (p, b) in enumerate(zip(PROMPTS, BUDGETS))}
    stop = {free[1][3]} if len(free[1]) > 3 else set()
    ref = {i: _hf_greedy(model, p, b, stop) for i, (p, b) in enumerate(zip(PROMPTS, BUDGETS))}
    assert all(len(g) <= b for g, b in zip(ref.values(), BUDGETS))
    tight = max(len(p) + b for p, b in zip(PROMPTS, BUDGETS))  # smallest legal ring: refilled rows wrap around it
    for slots, T in [(2, tight), (3, tight + 5), (4, R.cache_len(max(map(len, PROMPTS)), max(BUDGETS)))]:
        got = _kvt_greedy(model, slots=slots, cache_len=T, stop=stop)
        assert {i: g for i, (g, _f) in got.items()} == ref, (slots, T)
        assert all(fin == (bool(stop) and g[-1] in stop) for g, fin in got.values())


def test_moe_never_compiles_fullgraph(capsys):
    """compiled=True on an MoE model decodes eagerly (data-dependent routing breaks fullgraph), with a printed note;
    a dense ERNIE / Qwen3 model takes the compiled path."""
    moe, dense = _moe(), _dense()
    assert not moe._can_compile_fullgraph and dense._can_compile_fullgraph
    try:
        assert R._step_fn(moe, True) == moe.forward
        assert "eager decode" in capsys.readouterr().out
        T = max(len(p) + b for p, b in zip(PROMPTS, BUDGETS))
        assert _kvt_greedy(moe, slots=2, cache_len=T, stop=set(), compiled=True) == \
            _kvt_greedy(moe, slots=2, cache_len=T, stop=set())
    finally:
        R._COMPILED.pop(id(moe), None)


def test_prefix_geometry_is_checked():
    """A prefix cache with another model's KV heads (e.g. an unmapped source cache) is refused before the ring."""
    a, b = _dense(), _moe()
    wrong = [(k[:, :1], v[:, :1]) for k, v in arm_mod.native_prefix_cache(a, torch.tensor([PROMPTS[0]]))] + \
        [arm_mod.native_prefix_cache(a, torch.tensor([PROMPTS[0]]))[0]]
    job = R.GenJob(key=0, seed=0, length=len(PROMPTS[0]), budget=3,
                   start=lambda: (torch.zeros(97), tuple(wrong)))
    with pytest.raises(ValueError, match="geometry"):
        R.generate(b, [job], slots=1, cache_len=64, stop_ids=set(), greedy=True, on_done=lambda *a: None)


def test_text_helpers_per_family():
    q = "<think>\nhmm</think>\n\nAnswer: B<|im_end|>"
    assert R.final_part(q) == R.final_part(q, C.QWEN3) == "\n\nAnswer: B"
    assert R.think_answer("<think>\nnever closed") is None
    e = "Let me think </s> about it.\nAnswer: B<|end_of_sentence|>"
    assert R.final_part(e, C.ERNIE4_5) == "Let me think  about it.\nAnswer: B"
    assert R.think_answer(e, C.ERNIE4_5) == R.final_part(e, C.ERNIE4_5)  # no reasoning block: the whole reply
    assert R.chat_of_settings({"bench": "x"}) is C.QWEN3 and R.chat_of_settings({"chat": "ernie4_5"}) is C.ERNIE4_5
    # Qwen3 literals stay exported unchanged
    assert (R.HEAD, R.TAIL, R.NO_THINK) == ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n",
                                            "<think>\n\n</think>\n\n")


def test_memory_tables_ernie():
    assert R.KV_BYTES_PER_TOKEN["ernie-0.3B"] == 2 * 18 * 2 * 128 * 2
    assert R.KV_BYTES_PER_TOKEN["ernie-21B"] == 2 * 28 * 4 * 128 * 2
    assert R.auto_batch("ernie-21B", "ernie-0.3B", pad_to=4096, max_new=1024, gpu_bytes=80e9) == \
        R.auto_batch("ernie-21B", "ernie-0.3B", pad_to=4096, max_new=1024, gpu_bytes=80e9) >= 1


# ------------------------------------------------------------------------------------------------ tokenizers
ITEMS = [R.ReasonItem(id="a", context="The cat sat on the mat.\nIt was red.", question="What colour was it?", answer="red"),
         R.ReasonItem(id="b", context="```Python\ndef f(x):\n    return x\n```", question="Complete f.\n\nCompleted code:",
                      answer=None),
         R.ReasonItem(id="c", context="  padded context  ", question="  padded question? ", answer=None)]


def _ernie_tok():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(ERNIE_ID, revision=ERNIE_REV, local_files_only=True,
                                             cache_dir=os.environ.get("KVT_ERNIE_HUB_CACHE"))
    except Exception:  # noqa: BLE001
        pytest.skip("pinned ERNIE tokenizer not available")


def _qwen_tok():
    from transformers import AutoTokenizer

    from kvt.registry import load_tokenizer, resolve

    try:
        return load_tokenizer("1.7B")
    except Exception:  # noqa: BLE001  (offline: transformers 4.57 queries the Hub for a hub id; load the snapshot dir)
        pass
    try:
        from huggingface_hub import snapshot_download

        spec = resolve("1.7B")
        return AutoTokenizer.from_pretrained(snapshot_download(spec.model_id, revision=spec.revision,
                                                               local_files_only=True))
    except Exception:  # noqa: BLE001
        pytest.skip("pinned Qwen3 tokenizer not available")


@pytest.mark.parametrize("thinking", [True, False])
def test_build_ids_ernie_is_the_chat_template(thinking):
    tok = _ernie_tok()
    assert R.chat_format(tok) is C.ERNIE4_5
    for it in ITEMS:
        ids, split = R.build_ids(tok, it, thinking=thinking)  # no toggle: thinking on/off serve the same turn
        ref = tok.apply_chat_template([{"role": "user", "content": it.context.strip() + "\n\n" + it.question.strip()}],
                                      add_generation_prompt=True, tokenize=True)
        assert ids == ref
        assert tok.decode(ids[:split]) == "<|begin_of_sentence|>User: " + it.context.strip() + "\n\n"
        q_ids, q_split = R.build_ids(tok, it, with_context=False, thinking=thinking)
        assert q_ids == tok.apply_chat_template([{"role": "user", "content": it.question.strip()}],
                                                add_generation_prompt=True, tokenize=True)
    assert C.ERNIE4_5.stop_ids(tok) == {2, tok.convert_tokens_to_ids("<|end_of_sentence|>")}


@pytest.mark.parametrize("thinking", [True, False])
def test_build_ids_qwen_unchanged(thinking):
    """Qwen3: the ids of the former literal implementation (frozen copy below), and the stop ids it used."""
    tok = _qwen_tok()
    assert R.chat_format(tok) is C.QWEN3

    def old(it, with_context):
        ctx = (it.context.strip() + "\n\n" if it.question.strip() else it.context) if with_context else ""
        a = tok.encode("<|im_start|>user\n" + ctx, add_special_tokens=False)
        b = tok.encode(it.question.strip() + "<|im_end|>\n<|im_start|>assistant\n"
                       + ("" if thinking else "<think>\n\n</think>\n\n"), add_special_tokens=False)
        return a + b, len(a)

    for it in ITEMS + [R.ReasonItem(id="arena", context="a whole user turn ", question="", answer=None)]:
        for wc in (True, False):
            assert R.build_ids(tok, it, with_context=wc, thinking=thinking) == old(it, wc)
    assert C.QWEN3.stop_ids(tok) == {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}


def test_run_end_to_end_ernie(monkeypatch, tmp_path):
    """kvt.reason.run on the ERNIE tokenizer + a tiny random ERNIE (full vocabulary): ERNIE prompt ids, ERNIE stop ids,
    ``chat`` in the result key, rows re-read with the ERNIE format."""
    from types import SimpleNamespace

    from kvt import registry

    tok = _ernie_tok()
    model = _dense(vocab=len(tok))
    monkeypatch.setattr(registry, "load_model", lambda name, device, dtype: SimpleNamespace(model=model, tokenizer=tok))
    monkeypatch.setattr(registry, "load_tokenizer", lambda name: tok)
    monkeypatch.setenv("KVT_REASON_ROOT", str(tmp_path))
    seen = []
    gen = R.generate

    def spy(m, jobs, **kw):
        seen.append(kw["stop_ids"])
        return gen(m, jobs, **kw)

    monkeypatch.setattr(R, "generate", spy)
    R.REASON_BENCHES["t_ernie"] = R.ReasonBench(name="t_ernie", load=lambda: ITEMS, extract=lambda t: t.strip() or None,
                                                check=lambda p, it: p == it.answer, max_new=6, thinking=False)
    try:
        R.run("t_ernie", "ernie-0.3B", "ernie-0.3B", ["B"], examples=3, batch=2, max_new=6, seed=0, device="cpu",
              dtype="float32", compiled=False, gpu_gb=1.0, show=0)
    finally:
        R.REASON_BENCHES.pop("t_ernie", None)
    (path,) = tmp_path.rglob("*.jsonl")
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert lines[0]["settings"]["chat"] == "ernie4_5" and lines[0]["settings"]["thinking"] is False
    assert seen == [C.ERNIE4_5.stop_ids(tok)]
    rows = lines[1:]
    assert {r["id"] for r in rows} == {"a", "b", "c"}
    for r in rows:
        it = next(i for i in ITEMS if i.id == r["id"])
        assert r["prompt_tokens"] == len(R.build_ids(tok, it, thinking=False)[0])
        assert r["think_closed"] is False and r["think_tokens"] == 0
    back = R.read_results(path, R.ReasonBench(name="t_ernie", load=lambda: ITEMS, extract=lambda t: t,
                                              check=lambda p, it: True), {it.id: it for it in ITEMS})
    assert all("</s>" not in (r["pred"] or "") and "<|end_of_sentence|>" not in (r["pred"] or "") for r in back.values())
