"""CPU check of KvtInjectConnector on the installed vLLM's base class (vLLM venv, no GPU): scheduler arithmetic ->
metadata -> worker fill of a tiny 4-layer cache (torch indexer writer) -> rows read back; then a debug dump; then a
source capture (blocks held by ``request_finished``, freed by ``get_finished``); then the gemma4 and dsv4 plugins.
``CUDA_VISIBLE_DEVICES= python kvt_vllm/gates/connector_check.py``."""

from __future__ import annotations

import os
import sys
import tempfile
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt_vllm import layout as L  # noqa: E402

N, C, R, D, BS, NB = 4, 16, 8, 128, 4, 12


def _config(log: str):  # noqa: ANN202
    from vllm.config import KVTransferConfig

    hf = types.SimpleNamespace(num_hidden_layers=N, kv_lora_rank=C, qk_rope_head_dim=R, index_head_dim=D,
                               index_topk_freq=2, index_skip_topk_offset=2, index_topk_pattern=None,
                               model_type="glm_moe_dsa")
    kt = KVTransferConfig(kv_connector="KvtInjectConnector", kv_connector_module_path="kvt_vllm.inject",
                          kv_role="kv_both", kv_connector_extra_config={"log": log})
    return types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1,
                                              pipeline_parallel_size=1, tensor_parallel_size=1),
        cache_config=types.SimpleNamespace(cache_dtype="bfloat16", enable_prefix_caching=False),
        model_config=types.SimpleNamespace(hf_config=hf, model="/hub/snapshots/rev"),
        kv_transfer_config=kt)


def main() -> int:
    os.environ["KVT_INDEX_WRITER"] = "torch"
    from kvt_vllm import inject
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    ix_layers = L.vllm_index_layers(N, 2, 2)
    assert ix_layers == (0, 1, 3), ix_layers
    mla = [f"model.layers.{i}.self_attn.attn" for i in range(N)]
    idx = [f"model.layers.{i}.self_attn.indexer.k_cache" for i in ix_layers]
    groups = [types.SimpleNamespace(layer_names=mla, kv_cache_spec=types.SimpleNamespace(block_size=BS)),
              types.SimpleNamespace(layer_names=idx, kv_cache_spec=types.SimpleNamespace(block_size=BS))]
    kcc = types.SimpleNamespace(kv_cache_groups=groups)
    tmp = Path(tempfile.mkdtemp())
    T, n_ctx, prompt = 11, 9, 13
    g = torch.Generator().manual_seed(0)
    lat, kpe = torch.randn(N, T, C, generator=g).bfloat16(), torch.randn(N, T, R, generator=g).bfloat16()
    ix = torch.randn(len(ix_layers), T, D, generator=g).bfloat16()
    f = tmp / "doc.safetensors"
    L.save_kv(f, lat, kpe, ix, index_layers=ix_layers)
    cfg = _config(str(tmp / "log.jsonl"))
    sched = inject.KvtInjectConnector(cfg, KVConnectorRole.SCHEDULER, kcc)
    params = {"kvt_kv": str(f), "kvt_n_ctx": n_ctx, "kvt_row": "it0|first", "kvt_dump": str(tmp / "dump.safetensors"),
              "kvt_dump_n": n_ctx}
    req = types.SimpleNamespace(request_id="r0", kv_transfer_params=params, num_prompt_tokens=prompt)
    n, is_async = sched.get_num_new_matched_tokens(req, 0)
    assert (n, is_async) == (n_ctx, False)
    blk = [types.SimpleNamespace(block_id=b) for b in (7, 2, 10, 4)]
    blocks = types.SimpleNamespace(blocks=(blk, [types.SimpleNamespace(block_id=b) for b in (1, 5, 3, 0)]))
    sched.update_state_after_alloc(req, blocks, n)
    meta = sched.build_connector_meta(None)
    assert list(meta.fills) == ["r0"] and meta.fills["r0"].start == 0 and meta.fills["r0"].end == n_ctx
    assert not sched.build_connector_meta(None).fills                   # a fill is sent once
    worker = inject.KvtInjectConnector(cfg, KVConnectorRole.WORKER, kcc)
    caches = {**{m: torch.zeros(NB, BS, C + R, dtype=torch.bfloat16) for m in mla},
              **{i: torch.zeros(NB, 1, BS, D + 4, dtype=torch.uint8) for i in idx}}
    worker.register_kv_caches(caches)
    worker.bind_connector_metadata(meta)
    worker.start_load_kv(None)
    s_mla = L.slots_for([7, 2, 10, 4], BS, 0, n_ctx)
    s_ix = L.slots_for([1, 5, 3, 0], BS, 0, n_ctx)
    for i, name in enumerate(mla):
        a, b = L.read_mla(caches[name], s_mla, C)
        assert torch.equal(a, lat[i, :n_ctx]) and torch.equal(b, kpe[i, :n_ctx]), name
    for j, name in enumerate(idx):
        back = L.read_index(L.blocks3d(caches[name], D + 4), s_ix, D)
        err = float((back - ix[j, :n_ctx].float()).norm() / ix[j, :n_ctx].float().norm())
        assert err < 3e-2, (name, err)
    import vllm.distributed as vd

    orig = vd.get_tensor_model_parallel_rank
    vd.get_tensor_model_parallel_rank = lambda: 0
    try:
        worker.wait_for_save()
    finally:
        vd.get_tensor_model_parallel_rank = orig
    d = L.KvFile(tmp / "dump.safetensors")
    assert d.meta.n_ctx == n_ctx and torch.equal(d.mla(2, 0, n_ctx)[0], lat[2, :n_ctx])
    rec = (tmp / "log.jsonl").read_text().strip()
    assert '"local": 0' in rec and f'"injected": {n_ctx}' in rec
    bad = types.SimpleNamespace(request_id="r1", kv_transfer_params={**params, "kvt_n_ctx": prompt},
                                num_prompt_tokens=prompt)
    try:
        sched.get_num_new_matched_tokens(bad, 0)
        raise AssertionError("n_ctx == prompt must be refused")
    except ValueError:
        pass
    cap = tmp / "cap.safetensors"
    creq = types.SimpleNamespace(request_id="r2", kv_transfer_params={"kvt_capture": str(cap), "kvt_capture_n": n_ctx},
                                 num_prompt_tokens=n_ctx, num_computed_tokens=n_ctx)
    held, params = sched.request_finished_all_groups(creq, ([7, 2, 10, 4], [1, 5, 3, 0]))
    assert held is True and params == {"kvt_capture": str(cap)}
    worker.bind_connector_metadata(sched.build_connector_meta(None))
    worker.start_load_kv(None)
    vd.get_tensor_model_parallel_rank = lambda: 0
    try:
        worker.wait_for_save()
    finally:
        vd.get_tensor_model_parallel_rank = orig
    assert worker.get_transfer_results({"r2"}).finished_sending == {"r2"}
    worker.shutdown()
    c = L.RowsFile(cap)
    assert c.n == n_ctx and c.slots == ("latent", "rope_k") and c.extra["revision"] == "rev"
    assert torch.equal(c.get("rope_k", 1, 0, n_ctx), L.vllm_to_hf_rope(kpe[1, :n_ctx], R))
    gemma4_check(tmp)
    dsv4_check(tmp)
    print("connector check OK")
    return 0


def gemma4_check(tmp: Path) -> None:
    """The ``gemma4`` plugin through the connector: a tiny Gemma-4 text config (s, s, f), sliding layers in group 0
    (block size 4, null blocks before the window), the full layer in group 1 (block size 8); fill, read back, dump."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    from kvt_vllm import gemma4 as G
    from kvt_vllm import inject
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    w = 8
    hf = Gemma4TextConfig(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                          layer_types=["sliding_attention", "sliding_attention", "full_attention"],
                          num_attention_heads=4, num_key_value_heads=4, head_dim=16, global_head_dim=32,
                          num_global_key_value_heads=2, attention_k_eq_v=True, sliding_window=w,
                          num_kv_shared_layers=0, hidden_size_per_layer_input=0, max_position_embeddings=256)
    geo = [(4, 16), (4, 16), (2, 32)]
    names = [f"language_model.model.layers.{i}.self_attn.attn" for i in range(3)]
    groups = [types.SimpleNamespace(layer_names=names[:2], kv_cache_spec=types.SimpleNamespace(block_size=4)),
              types.SimpleNamespace(layer_names=names[2:], kv_cache_spec=types.SimpleNamespace(block_size=8))]
    kcc = types.SimpleNamespace(kv_cache_groups=groups)
    cfg = _config(str(tmp / "g4log.jsonl"))
    cfg.model_config.hf_config = hf
    n_ctx, prompt = 21, 24
    g = torch.Generator().manual_seed(1)
    k = [torch.randn(h, min(n_ctx, w - 1) if i < 2 else n_ctx, d, generator=g).bfloat16()
         for i, (h, d) in enumerate(geo)]
    v = [torch.randn(x.shape, generator=g).bfloat16() for x in k]
    f = tmp / "g4.safetensors"
    G.save_gemma4(f, k, v)
    sched = inject.KvtInjectConnector(cfg, KVConnectorRole.SCHEDULER, kcc)
    params = {"kvt_kv": str(f), "kvt_n_ctx": n_ctx, "kvt_row": "g4|first", "kvt_dump": str(tmp / "g4dump.safetensors"),
              "kvt_dump_n": n_ctx}
    req = types.SimpleNamespace(request_id="g0", kv_transfer_params=params, num_prompt_tokens=prompt)
    assert sched.get_num_new_matched_tokens(req, 0) == (n_ctx, False)
    sw = [0, 0, 0, 9, 3, 7]            # (21 - 8 + 1) // 4 = 3 null blocks, then real ones up to the prompt
    full = [2, 5, 11]
    blocks = types.SimpleNamespace(blocks=tuple([types.SimpleNamespace(block_id=b) for b in ids] for ids in (sw, full)))
    sched.update_state_after_alloc(req, blocks, n_ctx)
    meta = sched.build_connector_meta(None)
    worker = inject.KvtInjectConnector(cfg, KVConnectorRole.WORKER, kcc)
    caches = {n: torch.full((12, h, 4 if i < 2 else 8, 2 * d), 7.0, dtype=torch.bfloat16)
              for i, (n, (h, d)) in enumerate(zip(names, geo, strict=True))}
    worker.register_kv_caches(caches)
    worker.bind_connector_metadata(meta)
    worker.start_load_kv(None)
    for i, n in enumerate(names):
        bs, ids = (4, sw) if i < 2 else (8, full)
        lo = n_ctx - (w - 1) if i < 2 else 0
        s = L.slots_for(ids, bs, lo, n_ctx)
        got = caches[n][s // bs, :, s % bs].transpose(0, 1)
        assert torch.equal(got, torch.cat([k[i], v[i]], -1)), n
        if i < 2:
            assert bool((caches[n][0] == 7.0).all()), f"{n}: the null block was written"
    worker.wait_for_save()
    d = G.Gemma4File(tmp / "g4dump.safetensors")
    for i in range(3):
        assert torch.equal(d.kv(i, slice(None), d.meta.first[i], n_ctx)[0], k[i]), i


def dsv4_check(tmp: Path) -> None:
    """The ``dsv4`` plugin through the connector at V4 widths (head 512, rope 64, indexer 128): layers sliding / CSA /
    HCA, seven cache groups (null blocks before the sliding and state windows), ``ape`` from the bound modules; fill,
    read back, dump."""
    from kvt_vllm import dsv4 as D
    from kvt_vllm import inject
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    hd, rope, ix, w, n_ctx, prompt = 512, 64, 128, 128, 300, 310
    hf = types.SimpleNamespace(num_hidden_layers=3, compress_ratios=[0, 4, 128], head_dim=hd, qk_rope_head_dim=rope,
                               index_head_dim=ix, sliding_window=w, model_type="deepseek_v4")
    g = torch.Generator().manual_seed(2)
    r = lambda n, d: torch.randn(n, d, generator=g).bfloat16()   # noqa: E731
    rows = {"swa_main": [r(w - 1, hd), None, None], "swa": [None, r(w - 1, hd), r(w - 1, hd)],
            "csa": [None, r(75, hd), None], "csa_index": [None, r(75, ix), None], "hca": [None, None, r(2, hd)],
            "csa_state": [None, r(4, 4 * hd), None], "idx_state": [None, r(4, 4 * ix), None],
            "hca_state": [None, None, r(44, 2 * hd)]}
    f = tmp / "v4.safetensors"
    D.Dsv4().save(f, rows)
    pre = [f"model.layers.{i}.attn" for i in range(3)]
    spec = {pre[0] + ".swa_cache": (0, 64, 64, hd), pre[1] + ".swa_cache": (0, 64, 64, hd),
            pre[2] + ".swa_cache": (0, 64, 64, hd), pre[1]: (1, 256, 64, hd), pre[2]: (2, 256, 2, hd),
            pre[1] + ".indexer.k_cache": (3, 256, 64, ix + 4), pre[1] + ".compressor.state_cache": (4, 4, 4, 4 * hd),
            pre[2] + ".compressor.state_cache": (5, 8, 8, 2 * hd),
            pre[1] + ".indexer.compressor.state_cache": (6, 4, 4, 4 * ix)}
    window = {0: w, 4: 8, 5: 128, 6: 8}
    names = [[n for n, v in spec.items() if v[0] == k] for k in range(7)]
    bsz = [next(v[1] for v in spec.values() if v[0] == k) for k in range(7)]
    groups = [types.SimpleNamespace(layer_names=names[k], kv_cache_spec=types.SimpleNamespace(block_size=bsz[k]))
              for k in range(7)]
    ape = {(i, k): torch.randn(rate, width, generator=g) for i, k, rate, width in
           ((1, "c", 4, 2 * hd), (1, "i", 4, 2 * ix), (2, "c", 128, hd))}
    mods = {pre[1]: types.SimpleNamespace(compressor=types.SimpleNamespace(ape=ape[(1, "c")]),
                                          indexer=types.SimpleNamespace(compressor=types.SimpleNamespace(
                                              ape=ape[(1, "i")]))),
            pre[2]: types.SimpleNamespace(compressor=types.SimpleNamespace(ape=ape[(2, "c")]), indexer=None)}
    cfg = _config(str(tmp / "v4log.jsonl"))
    cfg.model_config.hf_config = hf
    cfg.compilation_config = types.SimpleNamespace(static_forward_context=mods)
    kcc = types.SimpleNamespace(kv_cache_groups=groups)
    blocks, nxt = [], 1
    for k in range(7):
        skipped = max(0, n_ctx - window[k] + 1) // bsz[k] if k in window else 0
        real = -(-prompt // bsz[k]) - skipped
        blocks.append([0] * skipped + list(range(nxt, nxt + real)))
        nxt += real
    sched = inject.KvtInjectConnector(cfg, KVConnectorRole.SCHEDULER, kcc)
    params = {"kvt_kv": str(f), "kvt_n_ctx": n_ctx, "kvt_row": "v4|first", "kvt_dump": str(tmp / "v4dump.safetensors"),
              "kvt_dump_n": n_ctx}
    req = types.SimpleNamespace(request_id="v0", kv_transfer_params=params, num_prompt_tokens=prompt)
    assert sched.get_num_new_matched_tokens(req, 0) == (n_ctx, False)
    sched.update_state_after_alloc(req, types.SimpleNamespace(blocks=tuple(
        [types.SimpleNamespace(block_id=b) for b in ids] for ids in blocks)), n_ctx)
    meta = sched.build_connector_meta(None)
    worker = inject.KvtInjectConnector(cfg, KVConnectorRole.WORKER, kcc)
    caches = {}
    for name, (_, _, cells, width) in spec.items():
        dt = torch.float32 if "state" in name else torch.uint8 if "k_cache" in name else torch.bfloat16
        caches[name] = torch.full((nxt + 1, 1, cells, width), 7, dtype=dt)
    worker.register_kv_caches(caches)
    worker.bind_connector_metadata(meta)
    worker.start_load_kv(None)
    for name in caches:
        assert bool((caches[name][0] == 7).all()), f"{name}: the null block was written"
    s = L.slots_for(blocks[1], 256, 0, n_ctx)
    got = caches[pre[1]].squeeze(1)[(s[::4] // 4) // 64, (s[::4] // 4) % 64]
    assert torch.equal(got, rows["csa"][1]), "CSA block rows"
    s = L.slots_for(blocks[4], 4, n_ctx - 4, n_ctx)
    st = caches[pre[1] + ".compressor.state_cache"].squeeze(1)[s // 4, s % 4]
    pos = torch.arange(n_ctx - 4, n_ctx)
    want = torch.cat([rows["csa_state"][1][:, :2 * hd].float(), rows["csa_state"][1][:, 2 * hd:].float()
                      + ape[(1, "c")][pos % 4]], 1)
    assert torch.equal(st, want), "CSA compressor state + ape"
    worker.wait_for_save()
    back = D.Dsv4File(tmp / "v4dump.safetensors").cache_rows()
    assert torch.equal(back["swa"][2], rows["swa"][2]) and torch.equal(back["hca"][2], rows["hca"][2])
    assert torch.equal(back["hca_state"][2].bfloat16(), rows["hca_state"][2])


if __name__ == "__main__":
    raise SystemExit(main())
