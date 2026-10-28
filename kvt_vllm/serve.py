"""Launch the long-lived vLLM OpenAI server of one ``configs/vllm.toml`` server (vLLM venv; arguments from
``python -m kvt.gen.vllm serve-args``): writes ``served.json`` (engine, GPU, connector code digest, limits) into the
run directory, then execs ``vllm serve`` with the kvt KV connector, a bf16 cache, no prefix caching, no checkpoint
sampling defaults and, for DeepSeek-V4, the ``kvt_vllm.worker_ext`` worker extension."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kvt_vllm importable from a checkout

from kvt_vllm import code_digest, revision_of, tokenizer_sha  # noqa: E402
from kvt_vllm.decode import CONNECTOR, ENGINE_KW, repo_on_path  # noqa: E402

WORKER_EXT = {"deepseek_v4": "kvt_vllm.worker_ext.KvtWorkerExtension"}
"""The worker extension each HF model type is served with."""


def model_type(model: str | Path) -> str:
    """The HF model type of a local snapshot directory ("" without a config)."""
    f = Path(model) / "config.json"
    cfg = json.loads(f.read_text()) if f.is_file() else {}
    return str((cfg.get("text_config") or cfg).get("model_type") or cfg.get("model_type") or "")


def command(a: argparse.Namespace) -> list[str]:
    """The ``vllm serve`` command line."""
    kv = {"kv_connector": CONNECTOR, "kv_connector_module_path": "kvt_vllm.inject", "kv_role": "kv_both",
          "kv_connector_extra_config": {"log": str(Path(a.run_dir) / "connector.jsonl")}}
    cmd = [a.vllm, "serve", a.model, "--tokenizer", a.tokenizer, "--served-model-name", a.name, "--host", a.host,
           "--port", str(a.port),
           "--tensor-parallel-size", str(a.tp), "--gpu-memory-utilization", str(a.gpu_mem),
           "--max-model-len", str(a.max_model_len), "--kv-cache-dtype", ENGINE_KW["kv_cache_dtype"],
           "--no-enable-prefix-caching", "--generation-config", ENGINE_KW["generation_config"], "--seed", "0",
           "--kv-transfer-config", json.dumps(kv)]
    cmd += ["--max-num-seqs", str(a.max_num_seqs)] if a.max_num_seqs else []
    ext = WORKER_EXT.get(model_type(a.model))
    cmd += ["--worker-extension-cls", ext] if ext else []
    extra = json.loads(a.engine_args)
    pinned = sorted({x.split("=")[0] for x in extra if x.startswith("--")} & {x for x in cmd if x.startswith("--")} |
                    {x for x in extra if "prefix-caching" in x})
    if pinned:
        raise SystemExit(f"engine_args {pinned}: kvt pins these flags")
    short = [x for x in extra if x.startswith("-") and not x.startswith("--") and not x[1:2].isdigit()]
    if short:
        raise SystemExit(f"engine_args {short}: spell flags out (--...) so pinned ones are caught")
    return cmd + extra


def served(a: argparse.Namespace) -> dict[str, str]:
    """``served.json``: what every row served by this server records, and what a client checks before sending."""
    import torch
    import vllm

    cfg = json.loads((Path(a.model) / "config.json").read_text())
    text = cfg.get("text_config") or cfg
    return {"engine": f"vllm-{vllm.__version__}", "sampler": f"vllm-{vllm.__version__}", "tp": str(a.tp),
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "model": str(a.model),
            "served_model_name": a.name, "connector": code_digest(), "max_model_len": str(a.max_model_len),
            "gpu_memory_utilization": str(a.gpu_mem), "devices": a.devices, "vocab": str(text["vocab_size"]),
            "model_type": model_type(a.model), "pid": str(os.getpid()),
            "revision": revision_of(a.model), "tokenizer": tokenizer_sha(a.tokenizer), "engine_args": a.engine_args}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="local snapshot directory")
    ap.add_argument("--tokenizer", required=True, help="the ModelSpec's pinned tokenizer directory")
    ap.add_argument("--name", required=True, help="served model name (the kvt ModelSpec name)")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--tp", type=int, required=True)
    ap.add_argument("--devices", required=True, help="CUDA_VISIBLE_DEVICES of the server")
    ap.add_argument("--gpu-mem", type=float, required=True)
    ap.add_argument("--max-model-len", type=int, required=True)
    ap.add_argument("--max-num-seqs", type=int, default=0)
    ap.add_argument("--engine-args", default="[]", help="JSON list of more vllm serve flags (never a pinned one)")
    ap.add_argument("--vllm", default=str(Path(sys.executable).with_name("vllm")))
    a = ap.parse_args(argv)
    for var in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):   # vLLM's allocator, not kvt's expandable segments
        os.environ.pop(var, None)
    os.environ["CUDA_VISIBLE_DEVICES"] = a.devices
    repo_on_path()
    run = Path(a.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    tmp = run / "served.json.tmp"
    tmp.write_text(json.dumps(served(a), indent=1, sort_keys=True) + "\n")
    tmp.replace(run / "served.json")
    cmd = command(a)
    print(" ".join(cmd), flush=True)
    os.execv(cmd[0], cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
