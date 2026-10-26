"""CPU-only import check of the vLLM side venv (run with CUDA_VISIBLE_DEVICES=""): versions, kernels, GLM-5.3 pieces.

Exit 1 when any check fails; prints one line per check.
"""

import importlib
import os
import sys

WANT = {"vllm": "0.32.0", "torch": "2.13.0+cu130", "flashinfer": "0.7.0.post1", "tilelang": "0.1.12"}
bad = []


def check(name, fn):
    try:
        print(f"ok   {name}: {fn()}")
    except Exception as e:  # noqa: BLE001 -- report every failing check, then exit 1
        bad.append(name)
        print(f"FAIL {name}: {type(e).__name__}: {e}")


def versions():
    got = {m: importlib.import_module(m).__version__ for m in WANT}
    wrong = {m: v for m, v in got.items() if v != WANT[m]}
    assert not wrong, f"want {WANT}, got {got}"
    return got


def torch_cuda():
    import torch

    assert torch.version.cuda.startswith("13.0"), torch.version.cuda
    archs = torch.cuda.get_arch_list()
    assert "sm_100" in archs, archs
    return f"cuda {torch.version.cuda}, archs {archs}"


def deep_gemm():
    from vllm.utils.deep_gemm import _import_deep_gemm
    from vllm.utils.import_utils import has_deep_gemm

    dg = _import_deep_gemm()
    assert has_deep_gemm() and dg is not None, "vLLM finds no DeepGEMM"
    need = ["fp8_fp4_mqa_logits", "fp8_fp4_paged_mqa_logits", "get_paged_mqa_logits_metadata"]
    missing = [n for n in need if not hasattr(dg, n)]
    assert not missing, f"missing {missing}"
    return f"{dg.__name__} {dg.__version__} (CUDA_HOME={os.environ.get('CUDA_HOME')})"


def flashinfer_kernels():
    import flashinfer_cubin
    import flashinfer_jit_cache

    return f"cubin {flashinfer_cubin.__version__}, jit_cache {flashinfer_jit_cache.__version__}"


def glm_model():
    from vllm.model_executor.models.registry import _VLLM_MODELS

    mod, cls = _VLLM_MODELS["GlmMoeDsaForCausalLM"]
    getattr(importlib.import_module(mod), cls)
    importlib.import_module("vllm.models.deepseek_v32")
    return f"GlmMoeDsaForCausalLM -> {mod}.{cls}"


def connectors():
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
    from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import DecodeBenchConnector

    assert issubclass(DecodeBenchConnector, KVConnectorBase_V1)
    return "KVConnectorBase_V1, DecodeBenchConnector"


def cache_ops():
    from vllm import _custom_ops as ops
    from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache

    assert hasattr(ops, "indexer_k_quant_and_cache")
    assert hasattr(DeepseekV32IndexerCache, "uses_shuffled_layout")
    return "ops.indexer_k_quant_and_cache, DeepseekV32IndexerCache.uses_shuffled_layout"


def sparse_backend():
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseBackend

    return FlashMLASparseBackend.get_name()


assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "run CPU-only: CUDA_VISIBLE_DEVICES=''"
for name, fn in [("versions", versions), ("torch", torch_cuda), ("deep_gemm", deep_gemm),
                 ("flashinfer kernels", flashinfer_kernels), ("glm-5.3 model", glm_model),
                 ("kv connectors", connectors), ("cache ops", cache_ops), ("FlashMLA sparse", sparse_backend)]:
    check(name, fn)
sys.exit(1 if bad else 0)
