"""The injection check: vLLM's own prefill cache of a prompt, dumped and injected back, must give the same next-token
distribution as the prefill itself (one forward each). Reads the dumps of ``vllm_gates.py layout``."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt_vllm.decode import read_jsonl  # noqa: E402
from kvt_vllm.gates.vllm_gates import TOPK, _params, engine  # noqa: E402
from kvt_vllm.layout import KvFile  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-model-len", type=int, default=204800)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--batch-tokens", type=int, default=16384)
    a = ap.parse_args(argv)
    from vllm.inputs import TokensPrompt

    llm = engine(a, a.dir)
    out = {}
    for q in read_jsonl(a.dir / "native" / "requests.jsonl").values():
        dump = a.dir / "dumps" / f"{q['row_id'].replace('|', '_')}.vllm.safetensors"
        if not dump.exists():
            continue
        m = KvFile(dump).meta.n_ctx
        prompt = TokensPrompt(prompt_token_ids=list(q["prompt_ids"][:m + 1]))
        own = _params(max_tokens=1, temperature=0.0, logprobs=TOPK)
        inj = _params(max_tokens=1, temperature=0.0, logprobs=TOPK, extra_args={"kv_transfer_params": {
            "kvt_kv": str(dump.resolve()), "kvt_n_ctx": m, "kvt_row": f"self:{q['row_id']}"}})
        # control: no injection, prefill [0, m) then the token at m alone (the decode path), trace-forced
        dec = _params(max_tokens=2, temperature=1.0, seed=0, logprobs=TOPK, ignore_eos=True,
                      trace_decode_token_ids=[int(q["prompt_ids"][m]), 0])
        p, r = (llm.generate([prompt], [s], use_tqdm=False)[0].outputs[0].logprobs[0] for s in (own, inj))
        c = llm.generate([TokensPrompt(prompt_token_ids=list(q["prompt_ids"][:m]))], [dec],
                         use_tqdm=False)[0].outputs[0].logprobs[1]
        p, r, c = ({int(t): v.logprob for t, v in d.items()} for d in (p, r, c))

        def diff(x: dict, y: dict) -> dict:
            common = set(x) & set(y)
            return {"top1_same": max(x, key=x.get) == max(y, key=y.get),
                    "kl_top": sum(math.exp(x[t]) * (x[t] - y[t]) for t in common),
                    "max_abs_dlogp_top": max(abs(x[t] - y[t]) for t in common), "top_overlap": len(common) / len(x)}

        out[q["row_id"]] = {"tokens": m, "injected_vs_decode_control": diff(c, r),
                            "prefill_vs_decode_control": diff(c, p), "injected_vs_prefill": diff(p, r),
                            "top5": {k: sorted(d.items(), key=lambda x: -x[1])[:5]
                                     for k, d in (("prefill", p), ("injected", r), ("decode", c))}}
        print(q["row_id"], json.dumps(out[q["row_id"]]), flush=True)
    (a.dir / "selftest.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
