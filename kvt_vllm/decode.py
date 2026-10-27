"""Phase B (vLLM venv): decode an exchange directory's ``requests.jsonl`` on vLLM with :mod:`kvt_vllm.inject`
loading each request's exported prefix; appends ``results.jsonl`` (resumable) and checks injected + cached == n_ctx
from the connector log. ``python kvt_vllm/decode.py --dir D --model <GLM-5.3 snapshot dir>``."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kvt_vllm importable from a checkout

ENGINE_KW = dict(kv_cache_dtype="bfloat16", enable_prefix_caching=False, generation_config="vllm")
"""Fixed engine settings: bf16 MLA cache (GLM-5.3 on SM10x would pick fp8 for 'auto'), no local prefix hits, no
sampling defaults from the checkpoint."""
CONNECTOR = "KvtInjectConnector"


def repo_on_path() -> None:
    """Put this checkout on PYTHONPATH so vLLM's engine-core and worker processes import ``kvt_vllm.inject``."""
    repo = str(Path(__file__).resolve().parents[1])
    parts = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if repo not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([repo, *parts])


def read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec.get("row_id") or rec.get("row")] = rec   # results / requests by row id
    return out


def sampling_kw(req: dict[str, Any], vocab: int) -> dict[str, Any]:
    """SamplingParams kwargs of a request line: kvt's profile (top_k >= vocab = no cut), its seed, budget and stop ids
    only (the tokenizer's EOS is not a stop unless kvt lists it)."""
    s = req["sampling"]
    if s is None:
        samp = dict(temperature=0.0)
    else:
        samp = dict(temperature=s["temperature"], top_p=s["top_p"], top_k=0 if s["top_k"] >= vocab else s["top_k"],
                    min_p=s["min_p"], presence_penalty=s["presence_penalty"])
    kw = dict(samp, seed=int(req["seed"]), max_tokens=int(req["max_new"]), stop_token_ids=list(req["stop_ids"]),
              ignore_eos=True, skip_special_tokens=False)
    return kw


def row_tag(root: Path, row_id: str) -> str:
    """A request's connector-log name: its exchange directory + row id (rows of several steps share one engine)."""
    return f"{root.name}/{row_id}"


def transfer_params(req: dict[str, Any], root: Path) -> dict[str, Any] | None:
    if not req.get("kv"):
        return None
    return {"kvt_kv": str((root / req["kv"]).resolve()), "kvt_n_ctx": int(req["n_ctx"]),
            "kvt_row": row_tag(root, req["row_id"])}


def check_injections(reqs: list[dict[str, Any]], log_path: Path, root: Path) -> list[str]:
    """Rows whose connector records are missing or do not satisfy local + injected == n_ctx."""
    recs: dict[str, list[dict[str, Any]]] = {}
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                recs.setdefault(r["row"], []).append(r)
    bad = []
    for q in reqs:
        if not q.get("kv"):
            continue
        got = recs.get(row_tag(root, q["row_id"]), [])
        if not got or any(r["local"] + r["injected"] != q["n_ctx"] or r["n_ctx"] != q["n_ctx"] for r in got):
            bad.append(q["row_id"])
    return bad


def make_llm(a: argparse.Namespace, root: Path, connector: bool) -> Any:
    from vllm import LLM

    kw: dict[str, Any] = dict(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_model_len,
                              gpu_memory_utilization=a.gpu_mem, seed=0, **ENGINE_KW)
    if a.max_num_seqs:
        kw["max_num_seqs"] = a.max_num_seqs
    if connector:
        kw["kv_transfer_config"] = {"kv_connector": CONNECTOR, "kv_connector_module_path": "kvt_vllm.inject",
                                    "kv_role": "kv_both",
                                    "kv_connector_extra_config": {"log": str(root / "connector.jsonl")}}
    return LLM(**kw)


def served(a: argparse.Namespace) -> dict[str, str]:
    import torch
    import vllm

    return {"engine": f"vllm-{vllm.__version__}", "kv": "bf16", "indexer": "fp8-ue8m0", "tp": str(a.tp),
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "sampler": f"vllm-{vllm.__version__}",
            "model": str(a.model)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, action="append", required=True, help="exchange directory; repeatable")
    ap.add_argument("--model", required=True, help="local GLM-5.3 snapshot directory")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-model-len", type=int, default=204800)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=0)
    ap.add_argument("--batch", type=int, default=512, help="requests per generate call (results flushed after each)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    repo_on_path()
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    todo_by: list[tuple[Path, list[dict[str, Any]]]] = []
    for root in a.dir:
        reqs = list(read_jsonl(root / "requests.jsonl").values())
        done = read_jsonl(root / "results.jsonl")
        todo = [q for q in reqs if done.get(q["row_id"], {}).get("digest") != q["digest"]]
        if a.limit:
            todo = todo[:a.limit]
        print(f"{root.name}: {len(todo)} of {len(reqs)} requests to decode", flush=True)
        over = [q["row_id"] for q in todo if len(q["prompt_ids"]) + int(q["max_new"]) > a.max_model_len]
        if over:   # vLLM would cap them short of the budget: an "error" row that no later round re-exports
            raise SystemExit(f"{len(over)} requests need more than --max-model-len {a.max_model_len}: {over[:5]}")
        if todo:
            todo_by.append((root, todo))
    if not todo_by:
        return 0
    log_root = a.dir[0]
    llm = make_llm(a, log_root, connector=any(q.get("kv") for _, todo in todo_by for q in todo))
    vocab = int(llm.llm_engine.model_config.get_vocab_size())
    prov = served(a)
    t0, n_tok = time.time(), 0
    flat = [(root, q) for root, todo in todo_by for q in todo]   # every dir's rows in the same batches
    for b in range(0, len(flat), a.batch):
        part = flat[b:b + a.batch]
        prompts = [TokensPrompt(prompt_token_ids=list(q["prompt_ids"])) for _, q in part]
        params = []
        for root, q in part:
            tp = transfer_params(q, root)
            params.append(SamplingParams(**sampling_kw(q, vocab),
                                         extra_args=None if tp is None else {"kv_transfer_params": tp}))
        outs = llm.generate(prompts, params, use_tqdm=False)
        short = []
        for (root, q), o in zip(part, outs, strict=True):
            c = o.outputs[0]
            n_tok += len(c.token_ids)
            if c.finish_reason != "stop" and len(c.token_ids) < int(q["max_new"]):
                short.append(q["row_id"])   # not written: a later run decodes it again
                continue
            with open(root / "results.jsonl", "a") as f:
                f.write(json.dumps({"row_id": q["row_id"], "digest": q["digest"], "ids": list(c.token_ids),
                                    "finish_reason": c.finish_reason, "stop_reason": c.stop_reason,
                                    "prompt_tokens": len(o.prompt_token_ids or ()),
                                    "num_cached_tokens": getattr(o, "num_cached_tokens", None), "served": prov})
                        + "\n")
        if short:
            raise SystemExit(f"vLLM ended {len(short)} rows short of their budget without a stop id: {short[:5]}")
        for root in dict.fromkeys(r for r, _ in part):
            bad = check_injections([q for r, q in part if r == root], log_root / "connector.jsonl", root)
            if bad:
                raise SystemExit(f"injection check failed (local + injected != n_ctx, or no record) for {bad[:5]}")
        dt = time.time() - t0
        print(f"{b + len(part)}/{len(flat)} rows, {n_tok} tokens, {n_tok / max(dt, 1e-9):.1f} tok/s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
