"""Capture six training states from an actual dedicated packed-vLLM engine.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m kvt_vllm.inkling_training_cli \
      --role mini --model /models/Inkling-2-Mini --revision MODEL_COMMIT --tp 1 \
      --documents train_documents_day1.jsonl --raw /results/raw-mini \
      --output /results/captures --document DOCUMENT_ID

Small: --role small --tp8 and its local model/revision, fresh raw-small directory.
Then: python -m scripts.inkling_ridge_capture assemble --documents DOCUMENTS \
      --captures /results/captures --output /results/features

Defaults:32768 tokens/document, stride16, chunk1024. Use --split select for held-out capture; the default selects training documents.
--length allows small fixtures. Raw directory must be fresh. Files are synced
per chunk and validated before publishing metadata; partial runs cannot be
assembled as complete captures. This CLI allocates a separate engine/GPU and
must NOT attach to a running service. It is not a latency benchmark.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from kvt_vllm.inkling_rpc import WORKER_EXTENSION
from kvt_vllm.inkling_training import MAX_CHUNK, merge_document, tensor_digest
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_ridge_capture import documents


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--role", choices=("mini", "small"), required=True)
    parser.add_argument("--model", type=Path, required=True, help="existing local released checkpoint")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--document", action="append")
    parser.add_argument("--split", choices=("train", "select"), default="train")
    parser.add_argument("--length", type=int, default=32768)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--raw", type=Path, required=True, help="fresh shared raw chunks directory")
    parser.add_argument("--output", type=Path, required=True, help="ridge capture root shared by mini/small")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--engine-config", type=Path)
    args = parser.parse_args()
    _require(args.model.is_dir() and args.revision and args.tp > 0 and args.stride > 0
             and 0 < args.chunk_size <= MAX_CHUNK, "local model, pinned revision, valid TP/stride/chunk required")
    rows = documents(args.documents, length=args.length)
    selected = [row for row in rows if row["split"] == args.split]
    if args.document:
        _require(set(args.document) <= {row["id"] for row in selected}, "document outside requested split")
        selected = [row for row in selected if row["id"] in args.document]
    _require(bool(selected), "no documents in requested split")
    raw = args.raw.resolve()
    raw.mkdir(parents=True, exist_ok=True)
    _require(not any(raw.iterdir()), "raw capture directory must be fresh")
    for row in selected:
        _require(not (args.output / args.role / digest(row["id"]) / "metadata.json").exists(),
                 "document already captured; select uncaptured documents")
    os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + os.pathsep + os.environ.get("PYTHONPATH", "")
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    config = dict(model=str(args.model.resolve()), revision=args.revision, tensor_parallel_size=args.tp,
                  worker_extension_cls=WORKER_EXTENSION,
                  dtype="bfloat16", kv_cache_dtype="bfloat16", enforce_eager=True, enable_prefix_caching=False,
                  async_scheduling=False, speculative_config=None, max_num_seqs=1, max_model_len=args.length + 1,
                  max_num_batched_tokens=args.chunk_size, enable_chunked_prefill=True, generation_config="vllm",
                  gpu_memory_utilization=args.gpu_memory_utilization, seed=0,
                  kv_transfer_config={"kv_connector": "InklingTrainingConnector", "kv_role": "kv_both",
                                      "kv_connector_module_path": "kvt_vllm.inkling_training_connector",
                                      "kv_connector_extra_config": {"directory": str(raw), "model_revision": args.revision,
                                                                    "capture_role": args.role,
                                                                    "stride": args.stride}})
    if args.engine_config:
        extra = json.loads(args.engine_config.read_text())
        _require(isinstance(extra, dict) and not (set(extra) & set(config)), "engine config overrides capture safeguards")
        config.update(extra)
    llm = LLM(**config)
    report = {"scope": "native-packed-vLLM-training-capture", "role": args.role, "complete": False,
              "split": args.split, "requested_documents": [row["id"] for row in selected], "documents": []}
    atomic_write(raw / "capture.json", report)
    for row in selected:
        artifact, embeddings = digest(row["id"]), None
        if args.role == "mini":
            replies = llm.collective_rpc("inkling_embeddings", args=(row["input_ids"], args.stride, str(raw), artifact))
            _require(len(replies) == args.tp and sorted(r["rank"] for r in replies) == list(range(args.tp))
                     and len({digest({k: v for k, v in r.items() if k != "rank"}) for r in replies}) == 1,
                     "embedding TP replicas disagree")
            value = torch.load(raw / f"{artifact}.embeddings.pt", map_location="cpu", weights_only=True)
            embeddings = value["embeddings"]
            _require(value["info"] in replies and tensor_digest(embeddings) == replies[0]["sha256"],
                     "embedding artifact digest mismatch")
        params = SamplingParams(max_tokens=1, temperature=0, ignore_eos=True, detokenize=False,
                                extra_args={"kv_transfer_params": {"inkling_action": "training", "inkling_artifact": artifact}})
        llm.generate([TokensPrompt(prompt_token_ids=row["input_ids"])], [params], use_tqdm=False)
        meta = merge_document(raw, row, args.output, role=args.role, world=args.tp, stride=args.stride, expected_split=args.split,
                              chunk_size=args.chunk_size, embeddings=embeddings)
        report["documents"].append({"id": row["id"], "states": len(meta["states"]),
                                    "metadata": str(args.output / args.role / artifact / "metadata.json")})
        report["complete"] = len(report["documents"]) == len(selected)
        atomic_write(raw / "capture.json", report)
        print(json.dumps(report["documents"][-1]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
