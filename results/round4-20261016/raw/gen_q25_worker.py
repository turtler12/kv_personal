"""72B self-study generation worker (round 4, W-DATA).

Reads the generic-selfstudy-q25-prompts-v1.jsonl rows assigned to this shard, generates with the pinned
Qwen/Qwen2.5-72B-Instruct via vLLM, and writes {id, response} jsonl (resumable: already-written ids are skipped).

Per-row seed: int(sha256(f"{seed_salt}|{row_id}").hexdigest()[:8], 16) — deterministic, identical on every host,
so the sharding layout cannot change the output. Sampling comes from the row itself (t0.7/top-p0.8/top-k20,
max_new_tokens 2048, stop at <|im_end|>). Prompts are raw chat-template strings; tokenized add_special_tokens=False.

Usage:
  python gen_q25_worker.py --prompts P.jsonl --out OUT.jsonl --shard K --num-shards N \
      --model-dir SNAPSHOT_DIR [--tp 4]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def row_seed(salt: str, rid: str) -> int:
    return int(hashlib.sha256(f"{salt}|{rid}".encode()).hexdigest()[:8], 16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--model-dir", required=True, help="exact pinned snapshot dir")
    ap.add_argument("--tp", type=int, default=4)
    a = ap.parse_args()

    rows = [json.loads(x) for x in Path(a.prompts).read_text(encoding="utf-8").splitlines() if x.strip()]
    mine = [r for i, r in enumerate(rows) if i % a.num_shards == a.shard]
    done = set()
    out = Path(a.out)
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    todo = [r for r in mine if r["id"] not in done]
    print(f"[shard {a.shard}/{a.num_shards}] {len(mine)} rows, {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return

    from vllm import LLM, SamplingParams

    llm = LLM(model=a.model_dir, tensor_parallel_size=a.tp, dtype="bfloat16",
              max_model_len=10_496, gpu_memory_utilization=0.92, enforce_eager=False)
    params = []
    for r in todo:
        s = r["sampling"]
        params.append(SamplingParams(temperature=s["temperature"], top_p=s["top_p"], top_k=s["top_k"],
                                     max_tokens=r["max_new_tokens"], seed=row_seed(r["seed_salt"], r["id"]),
                                     stop=["<|im_end|>"], include_stop_str_in_output=False))
    outs = llm.generate([r["prompt"] for r in todo], params)
    with out.open("a", encoding="utf-8") as f:
        for r, o in zip(todo, outs):
            f.write(json.dumps({"id": r["id"], "response": o.outputs[0].text,
                                "finish_reason": o.outputs[0].finish_reason,
                                "n_tokens": len(o.outputs[0].token_ids)}, ensure_ascii=False) + "\n")
    print(f"[shard {a.shard}] wrote {len(todo)} responses -> {out}", flush=True)


if __name__ == "__main__":
    main()
