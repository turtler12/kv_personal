"""CPU exactness test: the memory-lean ridge_distill objective (kvt.distill.DocObjective) has the SAME loss
and gradients as the plain implementation it replaced (kept verbatim below as `reference_loss`).

The lean version (needed for 16k/32k-token distillation context on one 80 GB GPU) changes only what is
materialised / kept for backward: logits_to_keep on the source prefill and the teacher pass, per-target-layer
activation checkpointing of the map, and a non-mutating prefix cache + per-decoder-layer checkpointing of
the student pass. Tiny random Qwen3 models (fp32, CPU), random ridge base with nonzero means.
"""

from __future__ import annotations

import unittest

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

N_KV, HEAD_DIM, VOCAB = 2, 16, 97


def _model(layers: int, seed: int, hidden: int):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=N_KV, head_dim=HEAD_DIM,
                      max_position_embeddings=256, tie_word_embeddings=False)
    cfg._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _base(n_src: int, n_tgt: int, k: int, seed: int):
    from kvt.mapper import LinearHeadMap, TargetLayerMap, TransferMapArtifact

    g = torch.Generator().manual_seed(seed)
    in_f = k * N_KV * HEAD_DIM
    layer_maps = []
    for t in range(n_tgt):
        lo = min(n_src - k, (t * n_src) // n_tgt)
        src = tuple(range(lo, lo + k))
        maps = {}
        for kind in ("key", "value"):
            x_mean = 0.1 * torch.randn(in_f, generator=g)
            maps[kind] = tuple(LinearHeadMap(
                weights=torch.randn(len(src) * N_KV * HEAD_DIM, HEAD_DIM, generator=g) / in_f ** 0.5,
                x_mean=x_mean, y_mean=0.1 * torch.randn(HEAD_DIM, generator=g),
                source_layers=src, target_layer=t, target_head=h, kind=kind) for h in range(N_KV))
        layer_maps.append(TargetLayerMap(target_layer=t, source_layers=src,
                                         key_maps=maps["key"], value_maps=maps["value"]))
    return TransferMapArtifact(source_model_id="s", source_revision="r", target_model_id="t", target_revision="r",
                               layer_maps=tuple(layer_maps), source_kv_heads=N_KV, head_dim=HEAD_DIM)


def reference_loss(obj, doc: list[int], di: int, pure_kl: bool = False):
    """The plain per-doc loss, verbatim from kvt/distill.py before the memory work (closure -> obj state):
    full-length source/teacher logits, DynamicCache from the legacy pairs, no checkpointing."""
    from kvt.cache_adapter import create_dynamic_cache, to_legacy_cache
    from kvt.calibration import split_prefix_continuation
    from kvt.distill import full_forward_kl, topk_forward_kl
    from kvt.mapper import CacheLayer, _concat_source_features

    cont_len, src_dev, tgt_dev, train_dev, rt_dtype = obj.cont_len, obj.src_dev, obj.tgt_dev, obj.train_dev, obj.rt_dtype
    source_layers = {lm.target_layer: lm.source_layers for lm in obj.ordered}
    n_kv, head_dim, rank, means, coefs, lora = obj.n_kv, obj.head_dim, obj.rank, obj.means, obj.coefs, obj.lora
    per_layer, plc, teacher, cfg = obj.per_layer, obj.plc, obj.teacher, obj.cfg

    def _map_differentiable(src_layers, positions):
        legacy = []
        for li, lm in enumerate(obj.ordered):
            layer = lm.target_layer
            out_kv = {}
            for kind in ("key", "value"):
                feats = _concat_source_features(
                    src_layers, source_layers[layer], source_kv_heads=n_kv, head_dim=head_dim,
                    positions=positions, source_rope=None, kind=kind,
                )
                x_mean, y_mean = means[(layer, kind)]
                centered = feats.to(train_dev, torch.float32) - x_mean
                flat = centered @ coefs[(layer, kind)] + y_mean
                if rank > 0:
                    a, b = lora[(layer, kind)]
                    flat = flat + (centered @ a) @ b
                s = flat.shape[1]
                heads = flat.view(1, s, n_kv, head_dim).permute(0, 2, 1, 3)
                if kind == "key":
                    heads = obj.tgt_rotary.apply_keys(heads.to(rt_dtype), positions, layer).to(train_dev)
                out_kv[kind] = heads.to(rt_dtype)
            legacy.append((out_kv["key"], out_kv["value"]))
        return legacy

    _prefix, _cont, split = split_prefix_continuation(doc, cont_len)
    prefix_ids = torch.tensor([doc[:split]], device=src_dev, dtype=torch.long)
    with torch.no_grad():
        src_out = obj.source_model(input_ids=prefix_ids, use_cache=True)
    legacy = to_legacy_cache(src_out.past_key_values)
    positions = torch.arange(split, device=src_dev)
    src_layers = [CacheLayer(keys=obj.src_rotary.strip_keys(key.float(), positions).to(train_dev, rt_dtype),
                             values=value.to(train_dev, rt_dtype)) for key, value in legacy]
    map_positions = torch.arange(split, device=train_dev)
    mapped = _map_differentiable(src_layers, map_positions)
    cache = create_dynamic_cache([(k.to(tgt_dev), v.to(tgt_dev)) for k, v in mapped])
    cont_tokens = torch.tensor([doc[split:split + cont_len]], device=tgt_dev, dtype=torch.long)
    cont_positions = torch.arange(split, split + cont_len, device=tgt_dev)
    if per_layer:
        plc.start(slice(0, cont_len))
    try:
        student = obj.target_model(input_ids=cont_tokens, past_key_values=cache, cache_position=cont_positions,
                                   position_ids=cont_positions.unsqueeze(0), use_cache=True)
    finally:
        s_capt = plc.stop() if per_layer else None
    student_logits = student.logits[0].to(train_dev)
    if teacher is None or per_layer:
        full_doc = torch.tensor([doc], device=tgt_dev, dtype=torch.long)
        if per_layer:
            plc.start(slice(split, split + cont_len))
        try:
            with torch.no_grad():
                t_out = obj.target_model(input_ids=full_doc, use_cache=False)
        finally:
            t_capt = plc.stop() if per_layer else None
        if teacher is None:
            kl = full_forward_kl(t_out.logits[0, split:split + cont_len, :].to(train_dev), student_logits)
        else:
            top_i, top_p = teacher[di]
            kl = topk_forward_kl(top_i.to(train_dev), top_p.to(train_dev), student_logits)
        if pure_kl:
            return kl
        loss = cfg.loss_kl * kl if cfg.loss_kl > 0 else torch.zeros((), device=train_dev)
        if per_layer:
            loss = loss + plc.loss(t_capt, s_capt)
        return loss
    top_i, top_p = teacher[di]
    return topk_forward_kl(top_i.to(train_dev), top_p.to(train_dev), student_logits)


def reference_teacher_topk(target_model, doc, cont_len, k):
    """Verbatim pre-change top-k teacher precompute (full-length logits, then slice)."""
    from kvt.calibration import split_prefix_continuation

    _prefix, _cont, split = split_prefix_continuation(doc, cont_len)
    with torch.no_grad():
        out = target_model(input_ids=torch.tensor([doc], dtype=torch.long), use_cache=False)
    logits = out.logits[0, split:split + cont_len, :].float()
    prob = torch.softmax(logits, dim=-1)
    top_p, top_i = torch.topk(prob, k, dim=-1)
    return top_i, top_p / top_p.sum(-1, keepdim=True)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestDistillMemoryExactness(unittest.TestCase):
    RTOL = 1e-6

    def _setup(self, *, rank: int = 4, teacher_topk: int | None = None, **loss_w):
        from kvt.distill import DistillConfig, DocObjective, PerLayerCapture, init_trainable, teacher_topk as ttopk

        torch.manual_seed(0)
        src, tgt = _model(3, seed=1, hidden=48), _model(4, seed=2, hidden=64)
        base = _base(3, 4, k=2, seed=3)
        cfg = DistillConfig(distill_rank=rank, continuation_len=8, teacher_topk=teacher_topk, **loss_w)
        dev = torch.device("cpu")
        params, coefs, lora, means = init_trainable(base, cfg, dev)
        with torch.no_grad():  # B starts at 0 (=> dL/dA = 0); randomise so every factor gets a real gradient
            for _a, b in lora.values():
                b.normal_(0.0, 0.05)
        g = torch.Generator().manual_seed(4)
        docs = [torch.randint(0, VOCAB, (40,), generator=g).tolist() for _ in range(3)]
        teacher = [ttopk(tgt, d, cfg.continuation_len, teacher_topk) for d in docs] if teacher_topk else None
        per_layer = any(v > 0 for k, v in loss_w.items() if k.startswith("loss_") and k not in ("loss_kl", "loss_every"))
        plc = PerLayerCapture(tgt, cfg, dev) if per_layer else None
        obj = DocObjective(src, tgt, base, cfg, coefs=coefs, lora=lora, means=means, teacher=teacher, plc=plc,
                           train_dev=dev, rt_dtype=torch.float32)
        return obj, params, docs

    def _loss_and_grads(self, fn, obj, params, docs):
        for p in params:
            p.grad = None
        total = 0.0
        for di, doc in enumerate(docs):  # gradient accumulation over docs, as in the training loop
            loss = fn(obj, doc, di) / len(docs)
            loss.backward()
            total += float(loss.detach())
        return total, [p.grad.detach().clone() for p in params]

    def _assert_same(self, obj, params, docs):
        from kvt.distill import DocObjective

        new_l, new_g = self._loss_and_grads(lambda o, d, i: DocObjective.loss(o, d, i), obj, params, docs)
        ref_l, ref_g = self._loss_and_grads(reference_loss, obj, params, docs)
        self.assertGreater(ref_l, 0.0)
        self.assertLessEqual(abs(new_l - ref_l), self.RTOL * abs(ref_l))
        self.assertEqual(len(new_g), len(ref_g))
        for gn, gr in zip(new_g, ref_g, strict=True):
            self.assertGreater(float(gr.abs().max()), 0.0)  # every adapter factor gets a real gradient
            torch.testing.assert_close(gn, gr, rtol=self.RTOL, atol=self.RTOL * float(gr.abs().max()))
        # held-out path (no grad, pure_kl): identical value as well
        with torch.no_grad():
            for di, doc in enumerate(docs):
                a = float(obj.loss(doc, di, pure_kl=True))
                b = float(reference_loss(obj, doc, di, pure_kl=True))
                self.assertLessEqual(abs(a - b), self.RTOL * abs(b))

    def test_default_full_kl_lowrank(self) -> None:
        self._assert_same(*self._setup(rank=4))

    def test_full_weight_rank0(self) -> None:
        self._assert_same(*self._setup(rank=0))

    def test_topk_teacher(self) -> None:
        self._assert_same(*self._setup(rank=4, teacher_topk=10))

    def test_per_layer_objective_still_exact(self) -> None:
        """Per-layer terms (archived methods) keep the plain student pass; map/logit changes still exact."""
        self._assert_same(*self._setup(rank=4, loss_attn_out=1.0, loss_hidden=0.5, loss_every=2))

    def test_nothing_prefix_sized_saved_for_backward(self) -> None:
        """The point of the change: on the default objective autograd keeps NO tensor that scales with the
        prefix length L (the reference keeps every target layer's fp32 features and GQA-expanded K/V)."""
        obj, _params, _docs = self._setup(rank=4)
        doc = torch.randint(0, VOCAB, (200,), generator=torch.Generator().manual_seed(6)).tolist()
        split = len(doc) - obj.cont_len  # 192 > every model dim (hidden 64, vocab 97)

        def saved_prefix_bytes(fn) -> int:
            tally = [0]

            def pack(t):
                if t.is_floating_point() and any(int(d) >= split for d in t.shape):  # (int positions: shared refs)
                    tally[0] += t.numel() * t.element_size()
                return t

            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                loss = fn(obj, doc, 0)
            loss.backward()
            return tally[0]

        from kvt.distill import DocObjective

        ref = saved_prefix_bytes(reference_loss)
        new = saved_prefix_bytes(lambda o, d, i: DocObjective.loss(o, d, i))
        self.assertGreater(ref, 0)
        self.assertEqual(new, 0, f"lean path saved {new} prefix-sized bytes (reference {ref})")

    def test_teacher_topk_precompute(self) -> None:
        from kvt.distill import teacher_topk

        tgt = _model(4, seed=2, hidden=64)
        doc = torch.randint(0, VOCAB, (40,), generator=torch.Generator().manual_seed(5)).tolist()
        new_i, new_p = teacher_topk(tgt, doc, 8, 10)
        ref_i, ref_p = reference_teacher_topk(tgt, doc, 8, 10)
        self.assertTrue(torch.equal(new_i, ref_i))
        torch.testing.assert_close(new_p, ref_p, rtol=self.RTOL, atol=0.0)

    def test_layer_forward_restored(self) -> None:
        """recompute_layers_in_backward restores each decoder layer's forward (incl. an instance wrapper)."""
        from kvt.distill import recompute_layers_in_backward

        tgt = _model(2, seed=2, hidden=64)
        marker = tgt.model.layers[1].forward  # simulate an accelerate-style instance forward on layer 1
        tgt.model.layers[1].forward = marker
        with recompute_layers_in_backward(tgt):
            self.assertIn("forward", tgt.model.layers[0].__dict__)
        self.assertNotIn("forward", tgt.model.layers[0].__dict__)
        self.assertIs(tgt.model.layers[1].__dict__["forward"], marker)

    def test_distill_artifact_end_to_end_cpu(self) -> None:
        """distill_artifact wiring (tiny models + random docs patched in): trains, selects, writes back."""
        from types import SimpleNamespace
        from unittest import mock

        from kvt.calibration import CalibrationSpec
        from kvt.distill import DistillConfig, distill_artifact

        models = {"S": _model(3, seed=1, hidden=48), "T": _model(4, seed=2, hidden=64)}
        g = torch.Generator().manual_seed(7)
        docs = [torch.randint(0, VOCAB, (40,), generator=g).tolist() for _ in range(5)]
        base = _base(3, 4, k=2, seed=3)
        cfg = DistillConfig(steps=3, eff_batch=2, eval_every=1, distill_docs=3, heldout_docs=2,
                            distill_seq_len=40, continuation_len=8, distill_rank=4, lr=1e-2)
        with mock.patch("kvt.registry.load_model", lambda name, **kw: SimpleNamespace(model=models[name], tokenizer=None)), \
                mock.patch("kvt.calibration.disjoint_docs", lambda *a, **kw: (docs[2:], docs[:2])):
            art = distill_artifact("S", "T", base, k=2, calibration=CalibrationSpec(), device="cpu",
                                   dtype="float32", config=cfg)
        self.assertEqual(art.metadata["stage"], "distilled")
        self.assertEqual(len(art.layer_maps), 4)
        for lm, lb in zip(art.layer_maps, base.layer_maps, strict=True):
            self.assertEqual(tuple(lm.key_maps[0].weights.shape), tuple(lb.key_maps[0].weights.shape))
        for layer in models["T"].model.layers:  # student layers' forward restored after training
            self.assertNotIn("forward", layer.__dict__)

    def test_prefix_cache_does_not_grow(self) -> None:
        from kvt.distill import prefix_cache

        k, v = torch.randn(1, N_KV, 5, HEAD_DIM), torch.randn(1, N_KV, 5, HEAD_DIM)
        cache = prefix_cache([(k, v)])
        nk, nv = torch.randn(1, N_KV, 2, HEAD_DIM), torch.randn(1, N_KV, 2, HEAD_DIM)
        for _ in range(2):  # a recomputation sees the same prefix
            ok, ov = cache.update(nk, nv, 0)
            self.assertTrue(torch.equal(ok, torch.cat([k, nk], -2)) and torch.equal(ov, torch.cat([v, nv], -2)))
            self.assertEqual(cache.get_seq_length(0), 5)


if __name__ == "__main__":
    unittest.main()
