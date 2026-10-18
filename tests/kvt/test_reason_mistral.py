"""1018 primary pair ministral-3B -> mistral-128B: the mistral3 chat family (kvt.chat.MISTRAL3) and decoding a
receiver whose layers are split over several GPUs (accelerate device_map).

* Chat: every arm uses the RECEIVER's chat template (Mistral-Medium-3.5-128B chat_template.jinja; system "", one user
  turn, reasoning_effort "none"): kvt.reason.build_ids == apply_chat_template ids, piecewise split on a token
  boundary. Needs the pinned 128B tokenizer files (``$KVT_MISTRAL_HUB_CACHE`` or the default HF cache; skips without).
* Multi-device decode (CPU float32, a tiny random MistralForCausalLM): kvt.decode.layer_devices is patched to report a
  two-device placement (``cpu`` / ``cpu:0`` are different torch.device values on the same memory), which drives the
  per-layer code paths -- the ring's per-layer StaticCache allocation / prefix copies (eager, never compiled), the
  per-layer prefix placement of kvt.decode.decode_boundary, the label device of score_continuation -- and their tokens
  / NLLs must equal the single-device run and HF ``generate``."""

import os

import pytest

torch = pytest.importorskip("torch")

from kvt import arm as arm_mod  # noqa: E402
from kvt import chat as C  # noqa: E402
from kvt import decode as D  # noqa: E402
from kvt import reason as R  # noqa: E402

RECEIVER_ID, RECEIVER_REV = "mistralai/Mistral-Medium-3.5-128B", "22b2b868a15677cfa6061277ed2f653d1349a9ab"


def _receiver_dir():
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(RECEIVER_ID, revision=RECEIVER_REV, local_files_only=True,
                                 cache_dir=os.environ.get("KVT_MISTRAL_HUB_CACHE"),
                                 allow_patterns=["tokenizer.json", "chat_template.jinja"])
    except Exception:  # noqa: BLE001
        pytest.skip("pinned Mistral-Medium-3.5-128B tokenizer files not available")


def _mistral_tok():
    from transformers import PreTrainedTokenizerFast

    d = _receiver_dir()
    if not os.path.exists(os.path.join(d, "tokenizer.json")):
        pytest.skip("pinned Mistral-Medium-3.5-128B tokenizer.json not available")
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(d, "tokenizer.json"), bos_token="<s>", eos_token="</s>",
                                  pad_token="<pad>", unk_token="<unk>")
    return tok, open(os.path.join(d, "chat_template.jinja")).read()


ITEMS = [R.ReasonItem(id="a", context="The cat sat on the mat.\nIt was red.", question="What colour was it?", answer="red"),
         R.ReasonItem(id="b", context="```Python\ndef f(x):\n    return x\n```", question="Complete f.\n\nCompleted code:",
                      answer=None),
         R.ReasonItem(id="c", context="  padded context  ", question="  padded question? ", answer=None),
         R.ReasonItem(id="d", context="Ein Text über Käse. 代码", question="Welche Farbe?", answer=None)]


def test_mistral3_family_mapping():
    assert C.family_of_model_id("mistralai/Ministral-3-3B-Instruct-2512-BF16") == "mistral3"
    assert C.family_of_model_id("mistralai/Mistral-Medium-3.5-128B") == "mistral3"
    assert all(C.for_model_type(t) is C.MISTRAL3 for t in ("mistral3", "ministral3", "mistral"))
    m = C.MISTRAL3
    assert (m.assistant_open(True), m.assistant_open(False)) == ("[/INST]", "[/INST]") and not m.supports_thinking
    assert R.chat_of_settings({"chat": "mistral3"}) is m


@pytest.mark.parametrize("thinking", [True, False])
def test_build_ids_is_the_receiver_chat_template(thinking):
    tok, tmpl = _mistral_tok()
    assert C.for_tokenizer(tok) is C.MISTRAL3 and R.chat_format(tok) is C.MISTRAL3

    def template(content):
        return tok.apply_chat_template([{"role": "system", "content": ""}, {"role": "user", "content": content}],
                                       chat_template=tmpl, add_generation_prompt=True, tokenize=True,
                                       reasoning_effort="none")

    for it in ITEMS:
        ids, split = R.build_ids(tok, it, thinking=thinking)
        assert ids == template(it.context.strip() + "\n\n" + it.question.strip())
        # piecewise: the context span ends on a token boundary, the head opens with the bos id
        assert ids[:split] == tok.encode(C.MISTRAL3.head + it.context.strip() + "\n\n", add_special_tokens=False)
        assert ids[0] == tok.bos_token_id == 1 and ids.count(1) == 1
        q_ids, _ = R.build_ids(tok, it, with_context=False, thinking=thinking)
        assert q_ids == template(it.question.strip())
    assert C.MISTRAL3.stop_ids(tok) == {2}
    text = tok.apply_chat_template([{"role": "system", "content": ""}, {"role": "user", "content": "X"}],
                                   chat_template=tmpl, add_generation_prompt=True, tokenize=False,
                                   reasoning_effort="none")
    assert text == C.MISTRAL3.head + "X" + C.MISTRAL3.tail


# ------------------------------------------------------------------------------------------------ multi-device decode
def _model(seed=0, layers=4):
    from transformers import MistralConfig, MistralForCausalLM

    torch.manual_seed(seed)
    cfg = MistralConfig(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                        sliding_window=None)
    cfg._attn_implementation = "sdpa"
    return MistralForCausalLM(cfg).eval()


TWO = [torch.device("cpu"), torch.device("cpu", 0)]  # distinct device values, same memory


@pytest.fixture
def two_devices(monkeypatch):
    calls = []

    def fake(model):
        calls.append(model)
        n = len(D.decoder_layers(model))
        return [TWO[i * 2 // n] for i in range(n)]  # first half "device 0", second half "device 1"

    monkeypatch.setattr(D, "layer_devices", fake)
    return calls


PROMPTS = [[3, 14, 15, 92, 65, 35], [8, 96, 7], [5, 71, 82, 81, 82, 84, 59, 4, 52], [1, 1, 3, 3, 5, 8, 13, 21, 34, 55],
           [42, 43]]
BUDGETS = [12, 20, 7, 16, 25]


def _start(model, p):
    res = arm_mod.run_native(model, torch.tensor([p]))
    return res.logits[0], res.cache


def _ring(model, *, slots, sample, compiled=False):
    got = {}
    jobs = [R.GenJob(key=i, seed=R.item_seed(0, f"it{i}"), length=len(p), budget=b, start=lambda p=p: _start(model, p))
            for i, (p, b) in enumerate(zip(PROMPTS, BUDGETS))]
    T = max(len(p) + b for p, b in zip(PROMPTS, BUDGETS))
    R.generate(model, jobs, slots=slots, cache_len=T, stop_ids=set(), greedy=not sample, stop_loops=False,
               compiled=compiled, on_done=lambda job, g, fin: got.__setitem__(job.key, list(g)))
    return got


def test_layer_device_helpers():
    from types import SimpleNamespace

    m = _model()
    assert len(D.decoder_layers(m)) == 4 and D.layer_devices(m) == [torch.device("cpu")] * 4
    assert not D.is_multi_device(m)
    layer = D.decoder_layers(m)[2]
    layer._hf_hook = SimpleNamespace(hooks=[SimpleNamespace(execution_device=1)])  # accelerate SequentialHook
    try:
        assert D.layer_device(m, 2) == torch.device("cuda", 1) and D.is_multi_device(m)
    finally:
        del layer._hf_hook
    assert D.decoder_layers(SimpleNamespace()) == []


def test_ring_on_two_devices_equals_one_device_and_hf_generate(two_devices, capsys):
    m = _model()
    hf = {}
    for i, (p, b) in enumerate(zip(PROMPTS, BUDGETS)):
        with torch.inference_mode():
            out = m.generate(torch.tensor([p]), attention_mask=torch.ones(1, len(p), dtype=torch.long),
                             max_new_tokens=b, do_sample=False, pad_token_id=0, eos_token_id=None)
        hf[i] = out[0, len(p):].tolist()
    multi_greedy = _ring(m, slots=2, sample=False, compiled=True)  # compiled request -> eager on several devices
    assert "eager decode (no CUDA graph across devices)" in capsys.readouterr().out
    assert id(m) not in R._COMPILED and two_devices  # never compiled; the placement helper was consulted
    assert multi_greedy == hf
    multi_sampled = {s: _ring(m, slots=s, sample=True) for s in (1, 3)}
    assert multi_sampled[1] == multi_sampled[3]  # a row's sampled tokens do not depend on the slot count


def test_ring_two_devices_matches_single_device_sampled(monkeypatch):
    m = _model()
    one = _ring(m, slots=2, sample=True)
    monkeypatch.setattr(D, "layer_devices", lambda model: [TWO[i * 2 // 4] for i in range(4)])
    assert _ring(m, slots=2, sample=True) == one


def test_decode_boundary_and_scoring_on_two_devices(monkeypatch):
    m = _model()
    doc, tail, cont = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]]), torch.tensor([[7, 8]]), torch.tensor([[11, 12, 13, 14]])
    prefix = arm_mod.native_prefix_cache(m, doc)
    ref = arm_mod.run_on_prefix(m, tail, prefix)
    ref_nll = D.score_continuation(m, ref.logits, ref.cache, cont)
    monkeypatch.setattr(D, "layer_devices", lambda model: [TWO[i * 2 // 4] for i in range(4)])
    got = arm_mod.run_on_prefix(m, tail, prefix)
    assert torch.equal(got.logits, ref.logits)
    assert D.score_continuation(m, got.logits, got.cache, cont) == ref_nll


def test_auto_batch_multi_gpu(monkeypatch):
    assert R.KV_BYTES_PER_TOKEN["ministral-3B"] == 2 * 26 * 8 * 128 * 2
    assert R.KV_BYTES_PER_TOKEN["mistral-128B"] == 2 * 88 * 8 * 128 * 2
    assert R.model_gpus("mistral-128B") == 3 and R.model_gpus("8B") == 1 and R.model_gpus("mistral-128B+lora:x") == 3
    monkeypatch.setenv("KVT_MODEL_GPUS", "mistral-128B=4")
    assert R.model_gpus("mistral-128B") == 4
    # single GPU: the historical expression
    g = 80e9
    for gen, pre in (("8B", "1.7B"), ("8B", None), ("32B", "8B")):
        kv = R.KV_BYTES_PER_TOKEN[gen]
        room = 0.92 * g - R.MODEL_BYTES[gen] - (R.MODEL_BYTES[pre] if pre else 0.0) - (
            8e9 + 3 * kv * 4096 + (R.KV_BYTES_PER_TOKEN[pre] * 4096 if pre else 0))
        assert R.auto_batch(gen, pre, pad_to=4096, max_new=2048, gpu_bytes=g) == \
            max(1, min(R.AUTO_BATCH_MAX, int(room // (kv * (4096 + 2048)))))
    # 3 x H200: the 128B (250 GB) + the 3B fit with room for several rows; one GPU cannot hold it
    three = R.auto_batch("mistral-128B", "ministral-3B", pad_to=32768, max_new=4096, gpu_bytes=141e9, gen_gpus=3)
    assert three > 1 and R.auto_batch("mistral-128B", "ministral-3B", pad_to=32768, max_new=4096, gpu_bytes=141e9) == 1
