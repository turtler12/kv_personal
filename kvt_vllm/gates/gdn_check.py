"""CPU check of the ``qwen3_5`` plugin on the installed vLLM (vLLM venv, no GPU): vLLM's own state shapes / dtypes
(``MambaStateShapeCalculator``, ``MambaSpec``), its cache views (``create_kv_cache_views``, layer- and
block-outermost) and its layer unpack (``MambaBase.bind_kv_cache``); then KvtInjectConnector scheduler -> metadata ->
worker fill -> the states as the GDN kernels read them == the kvt file, and a dump right after the fill round-trips.
``CUDA_VISIBLE_DEVICES= python kvt_vllm/gates/gdn_check.py``."""

from __future__ import annotations

import sys
import tempfile
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt_vllm import gdn as G  # noqa: E402
from kvt_vllm import layout as L  # noqa: E402

TYPES = ["linear_attention"] * 3 + ["full_attention"]
TEXT = dict(model_type="qwen3_5_text", layer_types=TYPES * 2, num_hidden_layers=8, num_key_value_heads=2, head_dim=32,
            linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
            linear_conv_kernel_dim=4)
NB, ABS, MAXLEN = 9, 32, 64      # blocks, attention block size, mamba block size (= max_model_len: cache mode none)


def _views(layout_name: str, block_outer: bool):  # noqa: ANN202
    """(kv_caches, groups, modules, specs) of the tiny hybrid as vLLM allocates and binds them."""
    from vllm.model_executor.layers.mamba.abstract import MambaBase
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator, MambaStateShapeCalculator
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheTensor, MambaSpec, create_kv_cache_views
    from vllm.v1.kv_cache_layout import KVCacheLayout

    t = types.SimpleNamespace(**TEXT)
    shapes = MambaStateShapeCalculator.gated_delta_net_state_shape(1, 2, 4, 16, 16, 4, 0)
    dtypes = MambaStateDtypeCalculator.gated_delta_net_state_dtype(torch.bfloat16, "auto", "float32")
    attn = FullAttentionSpec(block_size=ABS, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)
    page = attn.page_size_bytes
    mamba = MambaSpec(block_size=MAXLEN, shapes=tuple(shapes), dtypes=tuple(dtypes), page_size_padded=page,
                      mamba_cache_mode="none")
    names = {i: f"language_model.model.layers.{i}." + ("linear_attn" if x.startswith("linear") else "self_attn.attn")
             for i, x in enumerate(t.layer_types)}
    groups = [[names[3], names[7]], [names[0], names[4]], [names[1], names[5]], [names[2], names[6]]]
    raw = torch.zeros(len(groups) * 2 * NB * page, dtype=torch.int8)
    layout = getattr(KVCacheLayout, layout_name)
    caches: dict[str, torch.Tensor] = {}
    for g, layers in enumerate(groups):
        ls, bs = (page, 2 * page) if block_outer else (NB * page, page)
        tensor = KVCacheTensor(size=raw.numel(), layers=layers, layer_stride=ls, block_stride=bs,
                               offset=g * 2 * NB * page)
        caches.update(zip(layers, create_kv_cache_views(raw, attn if g == 0 else mamba, NB, layout, tensor)))
    modules = {}
    for n in (x for gl in groups[1:] for x in gl):
        mod = types.SimpleNamespace(get_state_shape=lambda: shapes, get_state_dtype=lambda: dtypes)
        MambaBase.bind_kv_cache(mod, caches[n])
        modules[n] = mod
    specs = {n: (attn if g == 0 else mamba) for g, gl in enumerate(groups) for n in gl}
    return t, caches, groups, modules, specs


def _rows(t: types.SimpleNamespace, n: int) -> dict[str, list[torch.Tensor | None]]:
    g = torch.Generator().manual_seed(0)
    rows: dict[str, list[torch.Tensor | None]] = {s: [None] * 8 for s in ("k", "v", "conv", "ssm")}
    for i, x in enumerate(t.layer_types):
        if x == "full_attention":
            rows["k"][i] = torch.randn(2, n, 32, generator=g).bfloat16()
            rows["v"][i] = torch.randn(2, n, 32, generator=g).bfloat16()
        else:
            rows["conv"][i] = torch.randn(2 * 32 + 64, 3, generator=g).bfloat16()
            rows["ssm"][i] = torch.randn(4, 16, 16, generator=g)
    return rows


def check(layout_name: str, block_outer: bool, tmp: Path) -> None:
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    from kvt_vllm import inject

    t, caches, groups, modules, specs = _views(layout_name, block_outer)
    n_ctx, prompt = 40, 44
    rows = _rows(t, n_ctx)
    f = tmp / f"doc-{layout_name}-{block_outer}.safetensors"
    G.Gdn().save(f, rows)
    kt = KVTransferConfig(kv_connector="KvtInjectConnector", kv_connector_module_path="kvt_vllm.inject",
                          kv_role="kv_both", kv_connector_extra_config={"log": str(tmp / "log.jsonl")})
    cfg = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1,
                                              pipeline_parallel_size=1, tensor_parallel_size=1),
        cache_config=types.SimpleNamespace(cache_dtype="bfloat16", enable_prefix_caching=False),
        model_config=types.SimpleNamespace(hf_config=t, model="/hub/snapshots/rev"), kv_transfer_config=kt,
        compilation_config=types.SimpleNamespace(static_forward_context=modules))
    kcc = types.SimpleNamespace(kv_cache_groups=[types.SimpleNamespace(layer_names=gl, kv_cache_spec=specs[gl[0]])
                                                 for gl in groups])
    sched = inject.KvtInjectConnector(cfg, KVConnectorRole.SCHEDULER, kcc)
    dump = tmp / f"dump-{layout_name}-{block_outer}.safetensors"
    params = {"kvt_kv": str(f), "kvt_n_ctx": n_ctx, "kvt_row": "it0", "kvt_dump": str(dump), "kvt_dump_n": n_ctx,
              "kvt_dump_at": "fill"}
    req = types.SimpleNamespace(request_id="r0", kv_transfer_params=params, num_prompt_tokens=prompt)
    assert sched.get_num_new_matched_tokens(req, 0) == (n_ctx, False)
    attn_ids, state = [6, 1], 4   # 40 positions in 32-token attention blocks; one state block per mamba group
    blocks = types.SimpleNamespace(blocks=tuple([types.SimpleNamespace(block_id=b) for b in ids]
                                                for ids in (attn_ids, [state], [state + 1], [state + 2])))
    sched.update_state_after_alloc(req, blocks, n_ctx)
    meta = sched.build_connector_meta(None)
    worker = inject.KvtInjectConnector(cfg, KVConnectorRole.WORKER, kcc)
    worker.register_kv_caches(caches)
    worker.bind_connector_metadata(meta)
    worker.start_load_kv(None)
    s = L.slots_for(attn_ids, ABS, 0, n_ctx)
    for i in (3, 7):
        kv = caches[groups[0][(i == 7)]]
        back = kv[s // ABS, :, s % ABS].transpose(0, 1)
        assert torch.equal(back[..., :32], rows["k"][i]) and torch.equal(back[..., 32:], rows["v"][i]), i
    sd = G.conv_layout() == "SD"
    for g, gl in enumerate(groups[1:], start=1):
        for name in gl:
            i = L.layer_of(name)
            conv_v, ssm_v = modules[name].kv_cache                  # what the GDN forward reads
            conv = conv_v.transpose(-1, -2) if sd else conv_v        # (dim, kernel - 1), as qwen_gdn_linear_attn
            b = state + g - 1
            assert torch.equal(conv[b], rows["conv"][i]), name
            assert torch.equal(ssm_v[b], rows["ssm"][i].transpose(-1, -2)), name
            assert not conv[state + 3].any() and not ssm_v[0].any()
    d = G.GdnFile(dump)
    assert d.n_ctx == n_ctx
    for i in (3, 7):
        assert torch.equal(d.kv(i, slice(None), 0, n_ctx)[0], rows["k"][i])
    for i in (0, 1, 2, 4, 5, 6):
        assert torch.equal(d.conv(i), rows["conv"][i]) and torch.equal(d.ssm(i), rows["ssm"][i])
    bad = {n: types.SimpleNamespace(kv_cache=tuple(x.clone() for x in m.kv_cache)) for n, m in modules.items()}
    cfg.compilation_config.static_forward_context = bad
    try:
        inject.KvtInjectConnector(cfg, KVConnectorRole.WORKER, kcc).register_kv_caches(caches)
        raise AssertionError("state views other than the layer's must be refused")
    except ValueError:
        pass


def main() -> int:
    tmp = Path(tempfile.mkdtemp())
    for name in ("LBHNC", "LBNHC", "BLHNC"):
        for outer in (False, True):
            check(name, outer, tmp)
    print("gdn check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
