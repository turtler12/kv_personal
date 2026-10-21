"""Golden values from the OLD HeteroFold calibration (``~/kvt_ref/kvt/attn_calib.py`` ``calibrate_artifact`` and
``~/kvt_ref/kvt/task_stage2.py`` ``calibrate_traces``, transformers 4.57.3) for ``tests/attn_calib/test_ac_golden.py``.
Run in a separate process with the old venv, from outside the repo:

    cd /tmp && PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 /home/xiaoqingsun004/kvt_ref_venv/bin/python \
        /home/xiaoqingsun004/kv_cache/tests/golden/E-hf-controls/capture_old.py

A tiny random fp32 Qwen3 pair (source 3 layers / hidden 48, receiver 4 layers / hidden 64, both 2 KV heads x 16) and
a centered per-head base map (target layer t reads source layers ``BANDS[t]``); models are loaded through a mocked
``kvt.registry.load_model`` exactly as the old tests did. Writes ``old_attn_calib.safetensors`` next to this file:

* ``src.*`` / ``tgt.*``: model weights; ``map.L{t}.{k|v}.{W,x_mean,y_mean}``: the base map (heads concatenated);
* ``loss.*``: one ``calibration_loss`` on random tensors (inputs + value);
* ``<run>.L{t}.{k|v}.{W,y_mean}``: the calibrated map of each run (heads concatenated), runs ``fixed`` (corpus,
  fixed_best), ``early`` (corpus, early_stop), ``traces`` (task traces, early_stop);
* metadata ``golden`` (JSON): docs, trace items, configs, seeds, and per run the metadata of the returned artifact
  (early-stopping curve, best step).
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
VOCAB, N_SPECIAL = 97, 16
BANDS = {0: (0, 1), 1: (0, 1), 2: (1, 2), 3: (1, 2)}
HD, KV = 16, 2
SEED = 123                        # torch.manual_seed right before each run (the B inits)
DOC_LEN, N_DOCS = 48, 5           # corpus: docs[2:] train, docs[:2] held out (the old tests' split)
CORPUS = dict(rank=4, epochs=2, tail_window=8, cal_train=3, cal_heldout=2, lr=0.05, warmup_frac=0.25,
              weight_decay=1e-4, grad_clip=1.0, init_std=0.02)
EARLY = dict(stopping="early_stop", es_eval_every=2, es_continuation=8, es_patience=100)
TRACE_PREFIX = (30, 26)           # two trace documents
TRACE_ITEMS = {"train": [(0, 5, 7), (1, 6, 5), (0, 4, 6)], "val": [(1, 5, 6), (0, 6, 4)]}   # (doc, q_len, t_len)
TRACES = dict(rank=4, epochs=1, lr=0.05, warmup_frac=0.2, weight_decay=1e-4, grad_clip=1.0, init_std=0.02,
              data="traces", trace_tokens=7, item_views=5, stopping="early_stop", es_eval_every=2,
              es_continuation=7, es_patience=100, cal_train=3, cal_heldout=2)


def qwen3(layers: int, hidden: int, seed: int) -> torch.nn.Module:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=KV, head_dim=HD, max_position_embeddings=256,
                      rope_theta=1_000_000.0, tie_word_embeddings=False, initializer_range=0.1, pad_token_id=0,
                      bos_token_id=None, eos_token_id=2)
    cfg._attn_implementation = "eager"
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(cfg).float().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def base_map():
    from kvt.mapper import LinearHeadMap, TargetLayerMap, TransferMapArtifact

    g = torch.Generator().manual_seed(7)
    layer_maps, tensors = [], {}
    for t, band in BANDS.items():
        d_in = KV * HD * len(band)
        kinds = {}
        for kind, slot in (("key", "k"), ("value", "v")):
            W = torch.randn(d_in, KV * HD, generator=g) / d_in ** 0.5
            xm = torch.randn(d_in, generator=g) * 0.1
            ym = torch.randn(KV * HD, generator=g) * 0.1
            tensors.update({f"map.L{t}.{slot}.W": W, f"map.L{t}.{slot}.x_mean": xm[None].clone(),
                            f"map.L{t}.{slot}.y_mean": ym})
            kinds[kind] = tuple(LinearHeadMap(weights=W[:, h * HD:(h + 1) * HD].contiguous(), x_mean=xm,
                                              y_mean=ym[h * HD:(h + 1) * HD].contiguous(), source_layers=band,
                                              target_layer=t, target_head=h, kind=kind) for h in range(KV))
        layer_maps.append(TargetLayerMap(target_layer=t, source_layers=band, key_maps=kinds["key"],
                                         value_maps=kinds["value"]))
    art = TransferMapArtifact(source_model_id="src", source_revision="r", target_model_id="tgt",
                              target_revision="r", layer_maps=tuple(layer_maps), source_kv_heads=KV, head_dim=HD)
    return art, tensors


def concat(art, prefix: str) -> dict[str, torch.Tensor]:
    out = {}
    for lm in art.layer_maps:
        for slot, maps in (("k", lm.key_maps), ("v", lm.value_maps)):
            out[f"{prefix}.L{lm.target_layer}.{slot}.W"] = torch.cat([torch.as_tensor(m.weights) for m in maps], 1)
            out[f"{prefix}.L{lm.target_layer}.{slot}.y_mean"] = torch.cat([torch.as_tensor(m.y_mean) for m in maps])
    return out


def loss_golden() -> dict[str, torch.Tensor]:
    import kvt.attn_calib as ac

    g = torch.Generator().manual_seed(11)
    H, Q, S, D, M = 4, 5, 12, HD, 24
    t = {"q": torch.randn(H, Q, D, generator=g), "kn": torch.randn(H, S, D, generator=g),
         "vn": torch.randn(H, S, D, generator=g), "km": torch.randn(H, S, D, generator=g),
         "vm": torch.randn(H, S, D, generator=g), "o": torch.randn(Q, M, generator=g),
         "wo": torch.randn(M, H * D, generator=g) * 0.2, "qpos": torch.arange(S - Q, S)}
    cfg = ac.AttnCalibConfig(key_kl_weight=0.7, key_out_weight=1.3, value_eps=1e-6)
    v = ac.calibration_loss(q=t["q"], k_native=t["kn"], v_native=t["vn"], k_mapped=t["km"], v_mapped=t["vm"],
                            o_native=t["o"], w_o=t["wo"], scaling=D ** -0.5, q_positions=t["qpos"], cfg=cfg)
    out = {f"loss.{k}": x for k, x in t.items()}
    out["loss.value"] = v.reshape(1)
    return out


def main() -> None:
    import kvt.attn_calib as ac
    from kvt.calibration import FINEWEB_1K
    from kvt.task_stage2 import TraceItem, calibrate_traces

    models = {"S": qwen3(3, 48, seed=1), "T": qwen3(4, 64, seed=2)}
    base, tensors = base_map()
    tensors.update({f"src.{k}": v for k, v in models["S"].state_dict().items()})
    tensors.update({f"tgt.{k}": v for k, v in models["T"].state_dict().items()})
    tensors.update(loss_golden())
    g = torch.Generator().manual_seed(5)
    docs = [torch.randint(N_SPECIAL, VOCAB, (DOC_LEN,), generator=g).tolist() for _ in range(N_DOCS)]
    meta: dict[str, object] = {"docs": docs, "bands": {str(k): list(v) for k, v in BANDS.items()}, "seed": SEED,
                               "corpus": CORPUS, "early": EARLY, "traces_cfg": TRACES}
    load = lambda name, **kw: SimpleNamespace(model=models[name], tokenizer=None)  # noqa: E731
    with tempfile.TemporaryDirectory() as tmp, \
            mock.patch("kvt.registry.load_model", load), \
            mock.patch("kvt.calibration.disjoint_docs", lambda *a, **kw: (docs[2:], docs[:2])), \
            mock.patch.dict(os.environ, {"KVT_CALIB_HOST_GB": "1000", "KVT_RESUME_ROOT": tmp}):
        runs = {"fixed": ac.AttnCalibConfig(**CORPUS), "early": ac.AttnCalibConfig(**CORPUS, **EARLY)}
        for name, cfg in runs.items():
            torch.manual_seed(SEED)
            art = ac.calibrate_artifact("S", "T", base, k=0, calibration=FINEWEB_1K, device="cpu", dtype="float32",
                                        config=cfg)
            tensors.update(concat(art, name))
            meta[name] = dict(art.metadata)
        # task traces: two documents, items = prefix + question + trace
        tg = torch.Generator().manual_seed(9)
        prefixes = [torch.randint(N_SPECIAL, VOCAB, (n,), generator=tg).tolist() for n in TRACE_PREFIX]
        items = {}
        for split, spec in TRACE_ITEMS.items():
            items[split] = []
            for j, (d, q_len, t_len) in enumerate(spec):
                rest = torch.randint(N_SPECIAL, VOCAB, (q_len + t_len,), generator=tg).tolist()
                items[split].append(TraceItem(id=f"{split}{j}", doc_id=f"doc{d}", ids=tuple(prefixes[d] + rest),
                                              split=len(prefixes[d]), q_len=q_len, t_len=t_len))
        info = lambda xs: {"used": len(xs), "path": "x", "sha256": "0" * 64, "looped": [], "empty": [],  # noqa: E731
                           "out_of_budget": [], "mean_trace_tokens": 1.0}
        cfg = ac.AttnCalibConfig(**TRACES)
        torch.manual_seed(SEED)
        art = calibrate_traces("S", "T", base, spec=FINEWEB_1K, cfg=cfg, device="cpu", dtype="float32",
                               items=(items["train"], items["val"], info(items["train"]), info(items["val"])))
        tensors.update(concat(art, "traces"))
        meta["traces"] = dict(art.metadata)
        meta["trace_items"] = {s: [{"id": it.id, "ids": list(it.ids), "split": it.split, "q_len": it.q_len,
                                    "t_len": it.t_len, "doc": it.doc_id} for it in xs] for s, xs in items.items()}
    out = HERE / "old_attn_calib.safetensors"
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(out), metadata={"golden": json.dumps(meta)})
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB)")
    for name in ("fixed", "early", "traces"):
        m = meta[name]
        print(name, {k: m[k] for k in m if k.startswith("calib_es_") and k in ("calib_es_best_step",
                                                                               "calib_es_curve")})


if __name__ == "__main__":
    main()
