"""Anchor-aware distillation (DistillConfig.anchor_tokens, 1017): CPU exactness + geometry + gradient flow.

Three guarantees, on tiny random Qwen3 models (fp32, CPU):

1. anchor_tokens=0 is EXACTLY the historical objective: loss, gradients and the pure_kl held-out value
   match the plain reference implementation (the same one tests/kvt/test_distill_memory.py keeps).
2. anchor_tokens=m>0 equals a step-by-step ANCHORED reference that mirrors the eval's deployed
   configuration (kvt/evaluate_benchmark.py split_ctx_window semantics): source prefills [0, P-m),
   the map bridges those positions, B runs the anchor span [P-m, P) over the mapped past as a SEPARATE
   forward, then the continuation over the extended cache; KL on the continuation rows vs the native
   teacher. Loss AND adapter gradients match the production single-forward implementation.
3. Gradients FLOW through B's recompute of the anchor span into the mapped prefix: every adapter
   factor gets a nonzero gradient at m>0, and the mapped prefix influences the loss (gradients differ
   from a run where the mapped past is detached).

Plus: split geometry (the source sees exactly P-m tokens; the student input is exactly the anchor span
+ continuation at the right positions), config validation, and runconfig hash stability (anchor_tokens=0
never enters hashes/serialisation, so every existing record is unchanged).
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


def plain_reference_loss(obj, doc: list[int], di: int, pure_kl: bool = False):
    """The HISTORICAL (anchor-free) per-doc loss, verbatim from kvt/distill.py before the memory work
    (same reference as tests/kvt/test_distill_memory.py): proves anchor_tokens=0 changed nothing."""
    from kvt.cache_adapter import create_dynamic_cache, to_legacy_cache
    from kvt.calibration import split_prefix_continuation
    from kvt.distill import full_forward_kl
    from kvt.mapper import CacheLayer, _concat_source_features

    cont_len, src_dev, tgt_dev, train_dev, rt_dtype = obj.cont_len, obj.src_dev, obj.tgt_dev, obj.train_dev, obj.rt_dtype
    source_layers = {lm.target_layer: lm.source_layers for lm in obj.ordered}
    n_kv, head_dim, rank, means, coefs, lora = obj.n_kv, obj.head_dim, obj.rank, obj.means, obj.coefs, obj.lora

    def _map_differentiable(src_layers, positions):
        legacy = []
        for lm in obj.ordered:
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
    mapped = _map_differentiable(src_layers, torch.arange(split, device=train_dev))
    cache = create_dynamic_cache([(k.to(tgt_dev), v.to(tgt_dev)) for k, v in mapped])
    cont_tokens = torch.tensor([doc[split:split + cont_len]], device=tgt_dev, dtype=torch.long)
    cont_positions = torch.arange(split, split + cont_len, device=tgt_dev)
    student = obj.target_model(input_ids=cont_tokens, past_key_values=cache, cache_position=cont_positions,
                               position_ids=cont_positions.unsqueeze(0), use_cache=True)
    student_logits = student.logits[0].to(train_dev)
    full_doc = torch.tensor([doc], device=tgt_dev, dtype=torch.long)
    with torch.no_grad():
        t_out = obj.target_model(input_ids=full_doc, use_cache=False)
    return full_forward_kl(t_out.logits[0, split:split + cont_len, :].to(train_dev), student_logits)


def anchored_reference_loss(obj, doc: list[int], di: int, pure_kl: bool = False, detach_mapped: bool = False):
    """Step-by-step ANCHORED reference: the deployed configuration (eval split_ctx_window semantics)
    written as two separate B forwards. Source prefills [0, P-m); the map bridges those positions; B runs
    the anchor span [P-m, P) over the mapped past (ONE forward, differentiable w.r.t. the adapter through
    the mapped KV), then the continuation over the extended cache; full-vocab forward KL on those rows vs
    the UNCHANGED native teacher. ``detach_mapped=True`` severs the mapped past from the graph (used to
    prove gradients really flow through B's anchor recompute)."""
    from kvt.cache_adapter import create_dynamic_cache
    from kvt.calibration import split_prefix_continuation
    from kvt.distill import full_forward_kl

    cfg, cont_len, tgt_dev, train_dev = obj.cfg, obj.cont_len, obj.tgt_dev, obj.train_dev
    m = int(cfg.anchor_tokens)
    _prefix, _cont, split = split_prefix_continuation(doc, cont_len)
    map_split = split - m
    assert map_split >= 1
    src_layers = obj.source_layers(doc[:map_split])
    mapped = [obj.map_layer(lm, src_layers, torch.arange(map_split, device=train_dev)) for lm in obj.ordered]
    if detach_mapped:
        mapped = [(k.detach(), v.detach()) for k, v in mapped]
    cache = create_dynamic_cache([(k.to(tgt_dev), v.to(tgt_dev)) for k, v in mapped])
    if m > 0:  # B natively recomputes the anchor span over the mapped past (run-on-prefix semantics)
        anchor_ids = torch.tensor([doc[map_split:split]], device=tgt_dev, dtype=torch.long)
        anchor_pos = torch.arange(map_split, split, device=tgt_dev)
        a_out = obj.target_model(input_ids=anchor_ids, past_key_values=cache, cache_position=anchor_pos,
                                 position_ids=anchor_pos.unsqueeze(0), use_cache=True)
        cache = a_out.past_key_values
    cont_tokens = torch.tensor([doc[split:split + cont_len]], device=tgt_dev, dtype=torch.long)
    cont_positions = torch.arange(split, split + cont_len, device=tgt_dev)
    student = obj.target_model(input_ids=cont_tokens, past_key_values=cache, cache_position=cont_positions,
                               position_ids=cont_positions.unsqueeze(0), use_cache=True)
    student_logits = student.logits[0].to(train_dev)
    full_doc = torch.tensor([doc], device=tgt_dev, dtype=torch.long)
    with torch.no_grad():
        t_out = obj.target_model(input_ids=full_doc, use_cache=False)
    return full_forward_kl(t_out.logits[0, split:split + cont_len, :].to(train_dev), student_logits)


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestAnchorAwareDistill(unittest.TestCase):
    RTOL = 1e-6

    def _setup(self, *, anchor_tokens: int, doc_len: int = 40, cont: int = 8, n_docs: int = 3, rank: int = 4):
        from kvt.distill import DistillConfig, DocObjective, init_trainable

        torch.manual_seed(0)
        src, tgt = _model(3, seed=1, hidden=48), _model(4, seed=2, hidden=64)
        base = _base(3, 4, k=2, seed=3)
        cfg = DistillConfig(distill_rank=rank, continuation_len=cont, anchor_tokens=anchor_tokens,
                            distill_seq_len=doc_len)
        dev = torch.device("cpu")
        params, coefs, lora, means = init_trainable(base, cfg, dev)
        with torch.no_grad():  # B starts at 0 (=> dL/dA = 0); randomise so every factor gets a real gradient
            for _a, b in lora.values():
                b.normal_(0.0, 0.05)
        g = torch.Generator().manual_seed(4)
        docs = [torch.randint(0, VOCAB, (doc_len,), generator=g).tolist() for _ in range(n_docs)]
        obj = DocObjective(src, tgt, base, cfg, coefs=coefs, lora=lora, means=means, teacher=None, plc=None,
                           train_dev=dev, rt_dtype=torch.float32)
        obj.teacher_memo_budget = 0  # exercise the on-the-fly teacher path deterministically
        return obj, params, docs

    def _loss_and_grads(self, fn, obj, params, docs):
        for p in params:
            p.grad = None
        total = 0.0
        for di, doc in enumerate(docs):
            loss = fn(obj, doc, di) / len(docs)
            loss.backward()
            total += float(loss.detach())
        return total, [p.grad.detach().clone() for p in params]

    # ---- 1. anchor_tokens=0 == the historical objective (bit-for-bit code path) ---------------------

    def test_anchor0_equals_plain_reference(self) -> None:
        from kvt.distill import DocObjective

        obj, params, docs = self._setup(anchor_tokens=0)
        new_l, new_g = self._loss_and_grads(lambda o, d, i: DocObjective.loss(o, d, i), obj, params, docs)
        ref_l, ref_g = self._loss_and_grads(plain_reference_loss, obj, params, docs)
        self.assertGreater(ref_l, 0.0)
        self.assertLessEqual(abs(new_l - ref_l), self.RTOL * abs(ref_l))
        for gn, gr in zip(new_g, ref_g, strict=True):
            self.assertGreater(float(gr.abs().max()), 0.0)
            torch.testing.assert_close(gn, gr, rtol=self.RTOL, atol=self.RTOL * float(gr.abs().max()))
        with torch.no_grad():  # held-out path too
            for di, doc in enumerate(docs):
                a = float(obj.loss(doc, di, pure_kl=True))
                b = float(plain_reference_loss(obj, doc, di, pure_kl=True))
                self.assertLessEqual(abs(a - b), self.RTOL * abs(b))

    # ---- 2. anchor m>0 == the two-step anchored reference (loss AND gradients) ----------------------

    def test_anchored_equals_two_step_reference(self) -> None:
        from kvt.distill import DocObjective

        obj, params, docs = self._setup(anchor_tokens=16)  # doc 40, cont 8 -> P=32, mapped prefix 16
        new_l, new_g = self._loss_and_grads(lambda o, d, i: DocObjective.loss(o, d, i), obj, params, docs)
        ref_l, ref_g = self._loss_and_grads(anchored_reference_loss, obj, params, docs)
        self.assertGreater(ref_l, 0.0)
        self.assertLessEqual(abs(new_l - ref_l), self.RTOL * abs(ref_l))
        for gn, gr in zip(new_g, ref_g, strict=True):
            torch.testing.assert_close(gn, gr, rtol=self.RTOL, atol=self.RTOL * max(1e-12, float(gr.abs().max())))
        with torch.no_grad():  # held-out checkpoint KL is the SAME anchored configuration
            for di, doc in enumerate(docs):
                a = float(obj.loss(doc, di, pure_kl=True))
                b = float(anchored_reference_loss(obj, doc, di, pure_kl=True))
                self.assertLessEqual(abs(a - b), self.RTOL * abs(b))

    def test_anchored_differs_from_plain(self) -> None:
        """The anchored objective is a genuinely different loss (B's exact KV on the anchor span)."""
        from kvt.distill import DocObjective

        obj, _params, docs = self._setup(anchor_tokens=16)
        with torch.no_grad():
            anchored = float(DocObjective.loss(obj, docs[0], 0, pure_kl=True))
            plain = float(plain_reference_loss(obj, docs[0], 0, pure_kl=True))
        self.assertGreater(abs(anchored - plain), 1e-8)

    # ---- 3. gradients flow THROUGH B's anchor recompute into the mapped prefix ----------------------

    def test_gradient_flows_through_anchor_span(self) -> None:
        from kvt.distill import DocObjective

        obj, params, docs = self._setup(anchor_tokens=16)
        _l, grads = self._loss_and_grads(lambda o, d, i: DocObjective.loss(o, d, i), obj, params, docs)
        for g in grads:  # every adapter factor gets a real gradient despite the mapped prefix sitting
            self.assertGreater(float(g.abs().max()), 0.0)  # behind B's frozen anchor-span forward
        # severing the mapped past (detach) removes the ONLY gradient path into the adapter -> the loss
        # either has no grad_fn at all (backward raises: the strongest form of the property) or every
        # adapter gradient is exactly zero. Either way, all gradient reaching the adapter in the real
        # objective flows through B's forward over the anchor span + continuation on the mapped cache.
        for p in params:
            p.grad = None
        try:
            for di, doc in enumerate(docs):
                loss = anchored_reference_loss(obj, doc, di, detach_mapped=True) / len(docs)
                loss.backward()
        except RuntimeError:  # "element 0 of tensors does not require grad": no path at all -- pass
            pass
        else:
            for p in params:
                self.assertTrue(p.grad is None or float(p.grad.abs().max()) == 0.0)

    # ---- geometry ------------------------------------------------------------------------------------

    def test_split_geometry(self) -> None:
        """The source sees exactly P-m tokens; the student input is the anchor span + continuation at
        positions [P-m, P+cont)."""
        from kvt.distill import DocObjective

        obj, _params, docs = self._setup(anchor_tokens=16)
        doc = docs[0]
        seen: dict = {}
        orig_src = obj.source_layers
        orig_tgt_fwd = obj.target_model.forward

        def spy_src(prefix, di=None):
            seen["src_len"] = len(prefix)
            seen["src_tokens"] = list(prefix)
            return orig_src(prefix, di)

        def spy_tgt(*a, **kw):
            if "past_key_values" in kw:
                seen["student_ids"] = kw["input_ids"][0].tolist()
                seen["student_pos"] = kw["cache_position"].tolist()
            return orig_tgt_fwd(*a, **kw)

        obj.source_layers = spy_src
        obj.target_model.forward = spy_tgt
        try:
            with torch.no_grad():
                obj.loss(doc, 0, pure_kl=True)
        finally:
            del obj.target_model.forward
            obj.source_layers = orig_src
        split = len(doc) - obj.cont_len  # P = 32
        m = obj.cfg.anchor_tokens
        self.assertEqual(seen["src_len"], split - m)
        self.assertEqual(seen["src_tokens"], doc[:split - m])
        self.assertEqual(seen["student_ids"], doc[split - m:])  # anchor span + continuation
        self.assertEqual(seen["student_pos"], list(range(split - m, len(doc))))

    def test_anchor_exceeding_prefix_raises(self) -> None:
        obj, _params, docs = self._setup(anchor_tokens=16)
        import dataclasses

        obj.cfg = dataclasses.replace(obj.cfg, distill_seq_len=48, anchor_tokens=39)  # doc 40, P=32 -> m>=P
        with self.assertRaisesRegex(ValueError, "anchor_tokens 39 >= prefix length 32"):
            with torch.no_grad():
                obj.loss(docs[0], 0, pure_kl=True)

    # ---- config validation ----------------------------------------------------------------------------

    def test_config_validation(self) -> None:
        from kvt.distill import DistillConfig

        DistillConfig(anchor_tokens=1024, distill_seq_len=4096)  # the 1017_aa7b arm: valid
        DistillConfig(anchor_tokens=512, distill_seq_len=2048)   # the faster arm: valid
        with self.assertRaisesRegex(ValueError, "leaves no mapped prefix"):
            DistillConfig(anchor_tokens=1024, distill_seq_len=1024)  # P=896 < m=1024: impossible
        with self.assertRaisesRegex(ValueError, "leaves no mapped prefix"):
            DistillConfig(anchor_tokens=896, distill_seq_len=1024)   # P=896 == m: no mapped prefix
        with self.assertRaisesRegex(ValueError, "must be >= 0"):
            DistillConfig(anchor_tokens=-1)
        for bad in (dict(onpolicy_frac=0.5), dict(moment_weight=0.1), dict(loss_hidden=1.0)):
            with self.assertRaisesRegex(ValueError, "composes only with the default objective"):
                DistillConfig(anchor_tokens=512, distill_seq_len=2048, **bad)

    # ---- runconfig identity: anchor_tokens=0 never enters hashes (existing records unchanged) ----------

    def test_runconfig_hash_stability_and_slug(self) -> None:
        from kvt.runconfig import BaseFit, DistillStage, RunConfig, _learned_dict

        stage_kw = dict(n_train=1280, n_heldout=100, context_len=4096, draw_len=0, steps=160, rank=16,
                        continuation=128, eff_batch=8, lr=3e-4, weight_decay=0.0, warmup_frac=0.05,
                        grad_clip=1.0, init_std=0.02, eval_every=5, train_means=False, teacher_topk=None,
                        loss_kl=1.0, loss_attn_out=0.0, loss_attn_map=0.0, loss_hidden=0.0, loss_every=1,
                        lr_schedule="constant", stopping="early_stop", es_patience=4, doc_overlap="allow")
        plain = DistillStage(**stage_kw)
        anchored = DistillStage(**stage_kw, anchor_tokens=1024)
        self.assertNotIn("anchor_tokens", _learned_dict(plain))      # default: dropped from hash/serialisation
        self.assertEqual(_learned_dict(anchored)["anchor_tokens"], 1024)
        base = BaseFit(corpus="fineweb", n_train=200, n_select=32, context_len=32768, stride=16,
                       draw_len=0, scan_limit=160000, extra_pool="rows250k-2250k")
        rc = lambda learned: RunConfig(method="ridge_distill", base=base, learned=learned,  # noqa: E731
                                       kv_nu=4, kv_center_ridge=False, seed=0)
        self.assertNotEqual(rc(plain).run_hash(), rc(anchored).run_hash())  # anchored = a different run
        self.assertIn("anchor1024", rc(anchored).slug())
        self.assertNotIn("anchor", rc(plain).slug())
        # round trip: to_dict/from_dict rebuilds (hash check inside from_dict)
        rebuilt = RunConfig.from_dict(rc(anchored).to_dict())
        self.assertEqual(rebuilt.learned.anchor_tokens, 1024)
        # stage_configs plumbs the knob into the DistillConfig `kvt learn` runs
        _attn, dcfg = rc(anchored).stage_configs()
        self.assertEqual(dcfg.anchor_tokens, 1024)
        self.assertEqual(dcfg.distill_seq_len, 4096)


if __name__ == "__main__":
    unittest.main()
