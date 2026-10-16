"""Regenerate contaminated q25 self-study rows with bumped seeds (attempt k: seed = row_seed + k).

Generates N_ATTEMPTS candidates per contaminated row in one vLLM load; writes all candidates with
their attempt number to --out. The picker (pick_clean.py logic inline in the merge step) chooses the
first clean candidate per row.
"""
import argparse
import hashlib
import json
from pathlib import Path


def row_seed(salt: str, rid: str) -> int:
    return int(hashlib.sha256(f"{salt}|{rid}".encode()).hexdigest()[:8], 16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--ids", required=True, help="comma-separated contaminated row ids")
    ap.add_argument("--out", required=True)
    ap.add_argument("--attempts", type=int, default=6)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tp", type=int, default=4)
    a = ap.parse_args()

    want = set(a.ids.split(","))
    rows = [json.loads(x) for x in Path(a.prompts).read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if r["id"] in want]
    assert {r["id"] for r in rows} == want, "missing prompt ids"

    from vllm import LLM, SamplingParams

    llm = LLM(model=a.model_dir, tensor_parallel_size=a.tp, dtype="bfloat16",
              max_model_len=10_496, gpu_memory_utilization=0.92)
    prompts, params, meta = [], [], []
    for r in rows:
        s = r["sampling"]
        base = row_seed(r["seed_salt"], r["id"])
        for k in range(1, a.attempts + 1):
            prompts.append(r["prompt"])
            params.append(SamplingParams(temperature=s["temperature"], top_p=s["top_p"], top_k=s["top_k"],
                                         max_tokens=r["max_new_tokens"], seed=base + k,
                                         stop=["<|im_end|>"], include_stop_str_in_output=False))
            meta.append((r["id"], k))
    outs = llm.generate(prompts, params)
    with Path(a.out).open("w", encoding="utf-8") as f:
        for (rid, k), o in zip(meta, outs):
            f.write(json.dumps({"id": rid, "attempt": k, "response": o.outputs[0].text,
                                "finish_reason": o.outputs[0].finish_reason}, ensure_ascii=False) + "\n")
    print(f"wrote {len(meta)} candidates -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
