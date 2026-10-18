"""CPU tests for the Mistral pair (kvt/mistral3.py, 1018): ministral-3B -> mistral-128B text models on transformers 4.57.

(a) our 4.57 Ministral3 == the transformers 5.6.2 reference (``Ministral3ForCausalLM``) on tiny random configs, one per
    real rope config (source: yarn factor 16, mscale_all_dim 1, llama_4_scaling_beta 0.1 with a small
    original_max_position_embeddings so the query scaling is active at test lengths; receiver: yarn factor 64,
    beta_fast 4, mscale_all_dim 0 -> attention_scaling 1.416, beta 0): same weights, prefill and cached-decode logits
    equal to fp32 tolerance. The reference runs in a separate interpreter with transformers 5.6.2 (``KVT_TF5_PYTHON``,
    default /home/xqsun/kv-venv5/bin/python; skipped when absent).
(b) the rotary adapter strips exactly what the model caches (strip(cache key) == k_proj output; no k_norm) and
    apply(strip(k)) == k, incl. attention_scaling 1.416 (inverted exactly: / s^2).
(c) the loader: tiny fake Mistral3-format checkpoints (3B layout: ``language_model.model.*`` tied; 128B layout:
    ``model.language_model.*`` + ``lm_head`` + FP8 e4m3 weights with ``weight_scale_inv`` / ``activation_scale``, vision
    keys) load into the right modules; the FP8 dequant equals 5.6's ``Fp8Dequantize`` on the same tensors.
(d) multi-device plumbing through ``kvt.decode.layer_devices`` (monkeypatched to a fake per-layer device list that
    alternates torch.device("cpu") / torch.device("cpu", 0) -- distinct devices that both live in host memory):
    DocObjective loss + gradients and kvt.arm.bridge_cache equal the single-device path; the receiver device map.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

TF5_PYTHON = os.environ.get("KVT_TF5_PYTHON", "/home/xqsun/kv-venv5/bin/python")
VOCAB = 97
IDS = dict(source_model_id="s", source_revision="r", target_model_id="t", target_revision="r")


def _text(kind: str, *, layers: int = 2, kv: int = 2) -> dict:
    """Tiny text_config with the REAL rope config of the source ("src") or the receiver ("rcv")."""
    if kind == "src":
        rope = dict(beta_fast=32.0, beta_slow=1.0, factor=16.0, llama_4_scaling_beta=0.1, mscale=1.0,
                    mscale_all_dim=1.0, original_max_position_embeddings=8, rope_theta=1e6, rope_type="yarn",
                    type="yarn")
        tie = True
    else:
        rope = dict(beta_fast=4.0, beta_slow=1.0, factor=64.0, llama_4_scaling_beta=0, mscale=1.0, mscale_all_dim=0.0,
                    original_max_position_embeddings=4096, rope_theta=1e6, rope_type="yarn", type="yarn")
        tie = False
    return dict(model_type="ministral3", hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                num_attention_heads=4, num_key_value_heads=kv, head_dim=16, vocab_size=VOCAB,
                max_position_embeddings=262144, rms_norm_eps=1e-5, tie_word_embeddings=tie, attention_dropout=0.0,
                sliding_window=None, hidden_act="silu", initializer_range=0.02, rope_parameters=rope)


def _model(kind: str, seed: int, **kw):
    from kvt.mistral3 import build_model, mistral_config

    cfg = mistral_config(_text(kind, **kw))
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(seed)
    model = build_model(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


_REFERENCE = textwrap.dedent('''
    import json, sys, types
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import Ministral3Config, Ministral3ForCausalLM
    d = sys.argv[1]
    job = json.load(open(d + "/job.json"))
    out = {}
    if job.get("model"):
        cfg = Ministral3Config(**job["text"])
        cfg._attn_implementation = "sdpa"
        model = Ministral3ForCausalLM(cfg).eval()
        sd = load_file(d + "/weights.safetensors")
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
        if cfg.tie_word_embeddings:
            assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
        ids = torch.tensor([job["ids"]])
        split = job["split"]
        with torch.no_grad():
            out["prefill"] = model(input_ids=ids).logits[0].contiguous()
            o = model(input_ids=ids[:, :split], use_cache=True)
            cache, steps = o.past_key_values, [o.logits[0, -1]]
            for t in range(split, ids.shape[1] - 1):
                o = model(input_ids=ids[:, t:t + 1], past_key_values=cache, use_cache=True)
                cache, steps = o.past_key_values, steps + [o.logits[0, -1]]
            out["decode"] = torch.stack(steps).contiguous()
            out["attention_scaling"] = torch.tensor(float(model.model.rotary_emb.attention_scaling))
    if job.get("fp8"):
        from transformers.integrations.finegrained_fp8 import Fp8Dequantize
        q = types.SimpleNamespace(quantization_config=types.SimpleNamespace(weight_block_size=None))
        t = load_file(d + "/fp8.safetensors")
        for name in job["fp8"]:
            r = Fp8Dequantize(q).convert({"weight$": [t[name + ".weight"]],
                                          "weight_scale_inv": [t[name + ".weight_scale_inv"]]}, full_layer_name=name)
            out["deq." + name] = r[name].contiguous()
    save_file(out, d + "/out.safetensors")
''')


def _run_reference(job: dict, tensors: dict[str, dict]) -> dict:
    from safetensors.torch import load_file, save_file

    with tempfile.TemporaryDirectory() as d:
        Path(d, "job.json").write_text(json.dumps(job))
        for fname, td in tensors.items():
            save_file({k: v.contiguous() for k, v in td.items()}, str(Path(d, fname)))
        Path(d, "ref.py").write_text(_REFERENCE)
        env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4")}
        r = subprocess.run([TF5_PYTHON, "-I", str(Path(d, "ref.py")), d], capture_output=True, text=True, env=env,
                           timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"reference failed:\n{r.stderr[-3000:]}")
        return load_file(str(Path(d, "out.safetensors")))


def _state(model) -> dict:
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if model.config.tie_word_embeddings:
        sd.pop("lm_head.weight", None)
    return sd


@unittest.skipUnless(HAVE_TORCH, "torch required")
class ReferenceTest(unittest.TestCase):
    @unittest.skipUnless(Path(TF5_PYTHON).exists(), "transformers 5.x reference interpreter not available")
    def test_logits_match_transformers_5(self) -> None:
        for kind, seed in (("src", 1), ("rcv", 2)):
            model = _model(kind, seed, layers=3)
            ids = torch.randint(0, VOCAB, (40,), generator=torch.Generator().manual_seed(seed)).tolist()
            split = 24
            ref = _run_reference({"model": True, "text": _text(kind, layers=3), "ids": ids, "split": split},
                                 {"weights.safetensors": _state(model)})
            with torch.no_grad():
                x = torch.tensor([ids])
                prefill = model(input_ids=x).logits[0]
                o = model(input_ids=x[:, :split], use_cache=True)
                cache, steps = o.past_key_values, [o.logits[0, -1]]
                for t in range(split, len(ids) - 1):
                    o = model(input_ids=x[:, t:t + 1], past_key_values=cache, use_cache=True)
                    cache, steps = o.past_key_values, steps + [o.logits[0, -1]]
            self.assertAlmostEqual(float(ref["attention_scaling"]), model.model.rotary_emb.attention_scaling, 6)
            torch.testing.assert_close(prefill, ref["prefill"], rtol=1e-5, atol=1e-5, msg=kind)
            torch.testing.assert_close(torch.stack(steps), ref["decode"], rtol=1e-5, atol=1e-5, msg=kind)
            # the query scaling matters at these lengths (source): without it the logits differ
            if kind == "src":
                with mock.patch.object(model.config, "llama_4_scaling_beta", 0.0), torch.no_grad():
                    plain = model(input_ids=x).logits[0]
                self.assertGreater(float((plain - ref["prefill"]).abs().max()), 1e-3)

    def test_attention_scaling_of_real_configs(self) -> None:
        self.assertAlmostEqual(_model("src", 0).model.rotary_emb.attention_scaling, 1.0, 9)
        import math

        self.assertAlmostEqual(_model("rcv", 0).model.rotary_emb.attention_scaling, 0.1 * math.log(64) + 1, 9)

    def test_query_scale_per_row_positions(self) -> None:
        from kvt.mistral3 import llama4_query_scale

        pos = torch.tensor([[0, 7, 8, 16], [30, 31, 32, 33]])
        s = llama4_query_scale(pos, 0.1, 8)
        self.assertEqual(tuple(s.shape), (2, 1, 4, 1))
        want = 1 + 0.1 * torch.log(1 + torch.floor(pos / 8))
        torch.testing.assert_close(s[:, 0, :, 0], want)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class RopeTest(unittest.TestCase):
    def test_strip_is_exact_inverse(self) -> None:
        from kvt.cache_adapter import to_legacy_cache
        from kvt.modeling import QwenRotaryAdapter

        for kind in ("src", "rcv"):
            model = _model(kind, 3)
            rope = QwenRotaryAdapter(model)
            self.assertFalse(rope.interleaved)
            caps = {}
            hooks = [l.self_attn.k_proj.register_forward_hook(lambda _m, _i, o, li=li: caps.__setitem__(li, o))
                     for li, l in enumerate(model.model.layers)]
            ids = torch.randint(0, VOCAB, (1, 30), generator=torch.Generator().manual_seed(4))
            with torch.no_grad():
                out = model(input_ids=ids, use_cache=True)
            for h in hooks:
                h.remove()
            pos = torch.arange(30)
            for li, (k, _v) in enumerate(to_legacy_cache(out.past_key_values)):
                pre = caps[li].view(1, 30, -1, 16).transpose(1, 2)
                self.assertTrue(torch.equal(rope.apply_keys(pre, pos), k))
                torch.testing.assert_close(rope.strip_keys(k, pos), pre, rtol=0, atol=1e-5)
                torch.testing.assert_close(rope.apply_keys(rope.strip_keys(k, pos), pos), k, rtol=0, atol=1e-5)
            if kind == "rcv":
                self.assertGreater(rope.attention_scaling, 1.4)


def _fp8_quantize(w):
    scale = (w.abs().max() / 448.0).to(torch.float32).reshape(())
    return (w / scale).to(torch.float8_e4m3fn), scale


def _write_checkpoint(model, d: Path, *, layout: str, fp8: bool) -> dict:
    """A fake Mistral3 checkpoint of ``model`` (two shards + index; vision keys; FP8 linear weights when ``fp8``)."""
    from safetensors.torch import save_file

    prefix = "language_model.model." if layout == "3B" else "model.language_model."
    shards: list[dict] = [{}, {}]
    weight_map, fp8_names = {}, []
    sd = _state(model)
    for i, (name, t) in enumerate(sorted(sd.items())):
        key = ("lm_head.weight" if name == "lm_head.weight" else prefix + name[len("model."):])
        shard = i % 2
        if fp8 and t.ndim == 2 and "_proj." in name:
            q, scale = _fp8_quantize(t)
            shards[shard][key] = q
            shards[1 - shard][key + "_scale_inv"] = scale  # the scale may live in ANOTHER shard
            shards[shard][key.replace(".weight", ".activation_scale")] = torch.tensor(0.5)
            weight_map[key + "_scale_inv"] = f"model-0000{2 - shard}-of-00002.safetensors"
            weight_map[key.replace(".weight", ".activation_scale")] = f"model-0000{shard + 1}-of-00002.safetensors"
            fp8_names.append((name, key))
        else:
            shards[shard][key] = t
        weight_map[key] = f"model-0000{shard + 1}-of-00002.safetensors"
    vis = ("vision_tower.transformer.layers.0.attention.q_proj.weight" if layout == "3B"
           else "model.vision_tower.transformer.layers.0.attention.q_proj.weight")
    shards[0][vis] = torch.zeros(3, 3)
    weight_map[vis] = "model-00001-of-00002.safetensors"
    for i, sh in enumerate(shards):
        save_file(sh, str(d / f"model-0000{i + 1}-of-00002.safetensors"))
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    return {"fp8": fp8_names, "shards": shards}


@unittest.skipUnless(HAVE_TORCH, "torch required")
class LoaderTest(unittest.TestCase):
    def _load(self, kind: str, layout: str, fp8: bool):
        from kvt.mistral3 import build_model, load_weights, mistral_config, _finish

        src = _model(kind, 5)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        info = _write_checkpoint(src, d, layout=layout, fp8=fp8)
        cfg = mistral_config(_text(kind))
        cfg._attn_implementation = "sdpa"
        dmap = {"model.embed_tokens": "cpu", "model.rotary_emb": "cpu", "model.layers": "cpu", "model.norm": "cpu",
                "lm_head": "cpu"}
        model = build_model(cfg, device="meta", dtype=torch.float32)
        stats = load_weights(model, d, dmap, dtype=torch.float32)
        model = _finish(model, dmap)
        return src, model, stats, info

    def test_bf16_layouts(self) -> None:
        for kind, layout in (("src", "3B"), ("rcv", "128B")):
            src, model, stats, _ = self._load(kind, layout, fp8=False)
            self.assertEqual(stats["fp8_dequantized"], 0)
            for (n, a), (_m, b) in zip(src.state_dict().items(), model.state_dict().items(), strict=True):
                self.assertTrue(torch.equal(a, b), n)
            if src.config.tie_word_embeddings:
                self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
            ids = torch.randint(0, VOCAB, (1, 12), generator=torch.Generator().manual_seed(6))
            with torch.no_grad():
                self.assertTrue(torch.equal(src(input_ids=ids).logits, model(input_ids=ids).logits))

    def test_fp8_dequant_matches_transformers_5(self) -> None:
        from kvt.mistral3 import dequantize_fp8

        _src, model, stats, info = self._load("rcv", "128B", fp8=True)
        self.assertEqual(stats["fp8_dequantized"], len(info["fp8"]))
        self.assertGreater(len(info["fp8"]), 0)
        merged = {**info["shards"][0], **info["shards"][1]}
        for name, key in info["fp8"]:
            want = merged[key].to(torch.float32) * merged[key + "_scale_inv"]
            self.assertTrue(torch.equal(dict(model.named_parameters())[name], want), name)
        if Path(TF5_PYTHON).exists():
            names = [key[: -len(".weight")] for _n, key in info["fp8"]]
            tensors = {}
            for _n, key in info["fp8"]:
                tensors[key] = merged[key]
                tensors[key + "_scale_inv"] = merged[key + "_scale_inv"]
            ref = _run_reference({"fp8": names}, {"fp8.safetensors": tensors})
            for (_n, key), base in zip(info["fp8"], names, strict=True):
                ours = dequantize_fp8(merged[key], merged[key + "_scale_inv"], dtype=torch.float32)
                self.assertTrue(torch.equal(ours, ref["deq." + base].to(torch.float32)), key)

    def test_accelerate_hooks_path(self) -> None:
        """The dispatch path (accelerate hooks on every module of the device map; forced on one CPU device here):
        same logits as the plain model, cached decode works, kvt.decode.layer_device reads the hooks, and a backward
        through recomputed (checkpointed) hooked layers reaches a trainable prefix cache."""
        from kvt.cache_adapter import to_legacy_cache
        from kvt.decode import is_multi_device, layer_device
        from kvt.distill import prefix_cache, recompute_layers_in_backward
        from kvt.mistral3 import _finish, build_model, load_weights, mistral_config

        src = _model("rcv", 12, layers=3)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        _write_checkpoint(src, Path(tmp.name), layout="128B", fp8=False)
        cfg = mistral_config(_text("rcv", layers=3))
        cfg._attn_implementation = "sdpa"
        dmap = {"model.embed_tokens": "cpu", "model.rotary_emb": "cpu", "model.norm": "cpu", "lm_head": "cpu",
                **{f"model.layers.{i}": "cpu" for i in range(3)}}
        model = build_model(cfg, device="meta", dtype=torch.float32)
        load_weights(model, tmp.name, dmap, dtype=torch.float32)
        model = _finish(model, dmap, force_hooks=True)
        self.assertIsNotNone(getattr(model.model.layers[1], "_hf_hook", None))
        self.assertEqual(layer_device(model, 1), torch.device("cpu"))
        self.assertFalse(is_multi_device(model))
        ids = torch.randint(0, VOCAB, (1, 16), generator=torch.Generator().manual_seed(13))
        with torch.no_grad():
            want = src(input_ids=ids).logits
            self.assertTrue(torch.equal(model(input_ids=ids).logits, want))
            o = model(input_ids=ids[:, :10], use_cache=True)
            o = model(input_ids=ids[:, 10:], past_key_values=o.past_key_values, use_cache=True)
            torch.testing.assert_close(o.logits, want[:, 10:], rtol=1e-5, atol=1e-5)
            kv = list(to_legacy_cache(model(input_ids=ids[:, :10], use_cache=True).past_key_values))
        for p in model.parameters():
            p.requires_grad_(False)
        params = [(k.clone().requires_grad_(True), v.clone().requires_grad_(True)) for k, v in kv]
        pos = torch.arange(10, 16)
        with recompute_layers_in_backward(model):
            logits = model(input_ids=ids[:, 10:], past_key_values=prefix_cache([(k * 1.0, v * 1.0) for k, v in params]),
                           cache_position=pos, position_ids=pos.unsqueeze(0), use_cache=True).logits
        torch.testing.assert_close(logits.detach(), want[:, 10:], rtol=1e-5, atol=1e-5)
        logits.float().logsumexp(-1).sum().backward()
        for k, v in params:
            self.assertTrue(float(k.grad.abs().max()) > 0 and float(v.grad.abs().max()) > 0)

    def test_load_ministral3_entry(self) -> None:
        from kvt.mistral3 import load_ministral3
        from kvt.modeling import PinnedCheckpoint

        src = _model("src", 14)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        _write_checkpoint(src, d, layout="3B", fp8=False)
        (d / "config.json").write_text(json.dumps({"model_type": "mistral3", "text_config": _text("src")}))
        spec = PinnedCheckpoint("x/y", "0" * 40, expected_layers=2, expected_kv_heads=2, expected_head_dim=16,
                                expected_rope_theta=1e6)
        with mock.patch("kvt.mistral3.load_tokenizer", lambda **k: "TOK"):
            lc = load_ministral3(spec, device="cpu", dtype="float32", snapshot=d)
        self.assertEqual(lc.tokenizer, "TOK")
        ids = torch.randint(0, VOCAB, (1, 12), generator=torch.Generator().manual_seed(15))
        with torch.no_grad():
            self.assertTrue(torch.equal(lc.model(input_ids=ids).logits, src(input_ids=ids).logits))
        bad = PinnedCheckpoint("x/y", "0" * 40, expected_layers=3)
        with mock.patch("kvt.mistral3.load_tokenizer", lambda **k: "TOK"), self.assertRaises(ValueError):
            load_ministral3(bad, device="cpu", dtype="float32", snapshot=d)

    def test_remap_and_device_map(self) -> None:
        from kvt.mistral3 import module_device, receiver_device_map, remap_key

        self.assertEqual(remap_key("language_model.model.layers.3.mlp.up_proj.weight"), "model.layers.3.mlp.up_proj.weight")
        self.assertEqual(remap_key("model.language_model.norm.weight"), "model.norm.weight")
        self.assertEqual(remap_key("lm_head.weight"), "lm_head.weight")
        self.assertIsNone(remap_key("model.vision_tower.x.weight"))
        self.assertIsNone(remap_key("model.multi_modal_projector.linear_1.weight"))
        gpus = ["cuda:0", "cuda:1", "cuda:2"]
        dmap = receiver_device_map(88, gpus, first_share=0.6)
        counts = [sum(1 for k, v in dmap.items() if k.startswith("model.layers.") and v == g) for g in gpus]
        self.assertEqual(sum(counts), 88)
        self.assertLess(counts[0], counts[1])
        self.assertEqual(counts, [20, 34, 34])
        self.assertEqual((dmap["model.embed_tokens"], dmap["lm_head"], dmap["model.norm"]), ("cuda:0", "cuda:2", "cuda:2"))
        layer_devs = [dmap[f"model.layers.{i}"] for i in range(88)]
        self.assertEqual(layer_devs, sorted(layer_devs))  # contiguous blocks in order
        self.assertEqual(module_device(dmap, "model.layers.20.self_attn.k_proj.weight"), "cuda:1")
        self.assertEqual(receiver_device_map(4, ["cpu"])["model.layers.3"], "cpu")


def _identity_artifact(layers: int, heads: int, head_dim: int):
    from kvt.mapper import LinearHeadMap, TargetLayerMap, TransferMapArtifact

    maps = []
    for t in range(layers):
        per = {}
        for kind in ("key", "value"):
            hm = []
            for h in range(heads):
                w = torch.zeros(heads * head_dim, head_dim)
                w[h * head_dim:(h + 1) * head_dim] = torch.eye(head_dim)
                hm.append(LinearHeadMap(weights=w, x_mean=torch.zeros(heads * head_dim), y_mean=torch.zeros(head_dim),
                                        source_layers=(t,), target_layer=t, target_head=h, kind=kind))
            per[kind] = tuple(hm)
        maps.append(TargetLayerMap(target_layer=t, source_layers=(t,), key_maps=per["key"], value_maps=per["value"]))
    return TransferMapArtifact(**IDS, layer_maps=tuple(maps), source_kv_heads=heads, head_dim=head_dim)


def _fake_devices(n: int) -> list:
    return [torch.device("cpu") if i % 2 == 0 else torch.device("cpu", 0) for i in range(n)]


@unittest.skipUnless(HAVE_TORCH, "torch required")
class MultiDevicePlumbingTest(unittest.TestCase):
    def test_docobjective_multi_device_equals_single(self) -> None:
        from kvt.calibration import capture_content_cache
        from kvt.distill import DistillConfig, DocObjective, fit_relative_depth_base, init_trainable
        from kvt.layer_selection import relative_depth_scores

        src, tgt = _model("src", 7, layers=2), _model("rcv", 8, layers=3)
        g = torch.Generator().manual_seed(9)
        base_docs = [torch.randint(0, VOCAB, (48,), generator=g).tolist() for _ in range(3)]
        sk, sv = capture_content_cache(src, base_docs, stride=1, dtype="float32")
        tk, tv = capture_content_cache(tgt, base_docs, stride=1, dtype="float32")
        base = fit_relative_depth_base(sk, sv, tk, tv, layer_scores=relative_depth_scores(2, 3), k=1,
                                       ridge_lambda=0.01, standardize=False, center=False, **IDS)
        cfg = DistillConfig(distill_rank=4, continuation_len=8)
        docs = [torch.randint(0, VOCAB, (40,), generator=g).tolist() for _ in range(2)]

        def run(multi: bool):
            torch.manual_seed(0)
            params, coefs, lora, means = init_trainable(base, cfg, torch.device("cpu"))
            with torch.no_grad():
                for _a, b in lora.values():
                    b.normal_(0.0, 0.05, generator=torch.Generator().manual_seed(1))
            patch = mock.patch("kvt.decode.layer_devices", lambda m: _fake_devices(len(m.model.layers))) if multi \
                else mock.patch("kvt.decode.layer_devices", lambda m: [torch.device("cpu")] * len(m.model.layers))
            with patch:
                obj = DocObjective(src, tgt, base, cfg, coefs=coefs, lora=lora, means=means, teacher=None, plc=None,
                                   train_dev=torch.device("cpu"), rt_dtype=torch.float32)
            self.assertEqual(obj.cache_devs is not None, multi)
            total = 0.0
            for di, doc in enumerate(docs):
                loss = obj.loss(doc, di)
                loss.backward()
                total += float(loss.detach())
            return total, [p.grad.clone() for p in params]

        l1, g1 = run(False)
        l2, g2 = run(True)
        self.assertTrue(l1 > 0.0 and l1 == l2)
        for a, b in zip(g1, g2, strict=True):
            self.assertTrue(bool(torch.isfinite(a).all()) and float(a.abs().max()) > 0.0)
            self.assertTrue(torch.equal(a, b))

    def test_bridge_cache_per_layer_devices(self) -> None:
        from kvt.arm import bridge_cache
        from kvt.cache_adapter import to_legacy_cache
        from kvt.modeling import QwenRotaryAdapter

        model = _model("rcv", 10, layers=3, kv=2)
        rope = QwenRotaryAdapter(model)
        art = _identity_artifact(3, 2, 16)
        ids = torch.randint(0, VOCAB, (1, 20), generator=torch.Generator().manual_seed(11))
        with torch.no_grad():
            native = to_legacy_cache(model(input_ids=ids, use_cache=True).past_key_values)
        one = bridge_cache(model, model, art, native, bridge="mapped", source_rope=rope, target_rope=rope)
        seen = []
        devs = _fake_devices(3)
        real_to = torch.Tensor.to

        def spy_to(self, *a, **k):
            if k.get("device") is not None:
                seen.append(k["device"])
            return real_to(self, *a, **k)

        with mock.patch("kvt.arm.layer_devices", lambda m: devs), mock.patch.object(torch.Tensor, "to", spy_to):
            multi = bridge_cache(model, model, art, native, bridge="mapped", source_rope=rope, target_rope=rope)
        for (k1, v1), (k2, v2), (kn, vn) in zip(one, multi, native, strict=True):
            self.assertTrue(torch.equal(k1, k2) and torch.equal(v1, v2))
            torch.testing.assert_close(k1, kn, rtol=0, atol=1e-5)  # identity map: native cache back
        self.assertIn(torch.device("cpu", 0), seen)


if __name__ == "__main__":
    unittest.main()


class RealConfigTest(unittest.TestCase):
    """The pinned configs / tokenizer (configs-only HF cache, e.g. HF_HUB_CACHE=/home/xqsun/hf-mistral-cfg)."""

    def _snap(self, name: str):
        from kvt.mistral3 import snapshot_path
        from kvt.registry import resolve

        spec = resolve(name)
        try:
            return spec, snapshot_path(spec.model_id, spec.revision, local_files_only=True, weights=False)
        except Exception:  # noqa: BLE001 - not in the local cache
            self.skipTest(f"{name} config not in the local HF cache")

    @unittest.skipUnless(HAVE_TORCH, "torch required")
    def test_pins_and_rope(self) -> None:
        import math

        from kvt.mistral3 import mistral_config, text_config_dict
        from kvt.modeling import assert_expected_shape, infer_model_shape

        for name, beta, scaling in (("ministral-3B", 0.1, 1.0), ("mistral-128B", 0.0, 0.1 * math.log(64) + 1)):
            spec, snap = self._snap(name)
            cfg = mistral_config(text_config_dict(snap / "config.json"))
            assert_expected_shape(spec, infer_model_shape(cfg))
            self.assertEqual(cfg.llama_4_scaling_beta, beta)
            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

            _inv, att = ROPE_INIT_FUNCTIONS["yarn"](cfg, "cpu")
            self.assertAlmostEqual(att, scaling, 9)

    def test_tokenizer(self) -> None:
        from kvt.mistral3 import load_tokenizer

        self._snap("mistral-128B")
        tok = load_tokenizer(local_files_only=True)
        self.assertEqual((tok.unk_token_id, tok.bos_token_id, tok.eos_token_id, tok.pad_token_id), (0, 1, 2, 11))
        self.assertEqual(len(tok), 131072)
        ids = tok("Hello world").input_ids
        self.assertEqual(ids[0], 1)
        self.assertEqual(tok("Hello world", add_special_tokens=False).input_ids, ids[1:])
        self.assertEqual(tok.convert_ids_to_tokens([34, 35]), ["[THINK]", "[/THINK]"])
