"""GPU gates, vLLM side (vLLM venv; files from ``prep.py export``): ``layout`` = gate (a), ``sample`` = the forced
tokens, ``force`` = teacher-forced log-probs of three vLLM arms (native prefill, GLM-5.3's own HF cache injected,
the mapped cache injected), ``compare`` = gates (a)-(c) from the saved files; ``all`` = layout + sample + force on one
engine. Commands: kvt_vllm/gates/README.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt_vllm import layout as L  # noqa: E402
from kvt_vllm.decode import ENGINE_KW, read_jsonl, repo_on_path  # noqa: E402

TOPK = 20
ARMS = {"vllm_native": None, "vllm_inj_native": "native", "vllm_inj_map": "map"}
"""vLLM arm -> exchange subdirectory whose cache it injects (None: vLLM prefills the whole prompt)."""


def nrmse(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def compare_files(got: L.KvFile, ref: L.KvFile, n: int) -> dict[str, float]:
    """NRMSE of latent / k_pe / index positions [0, n) over all layers (``got`` vs ``ref``) and the worst layer's."""
    out: dict[str, float] = {}
    for name in ("latent", "k_pe"):
        j = int(name == "k_pe")
        per = [nrmse(got.mla(i, 0, n)[j], ref.mla(i, 0, n)[j]) for i in range(ref.meta.layers)]
        out[name], out[name + "_worst"] = sum(per) / len(per), max(per)
    if ref.meta.index_layers:
        per = [nrmse(got.index(i, 0, n), ref.index(i, 0, n)) for i in ref.meta.index_layers]
        out["index"], out["index_worst"] = sum(per) / len(per), max(per)
    return out


def engine(a: argparse.Namespace, root: Path) -> Any:
    from vllm import LLM

    repo_on_path()
    # enable_trace_replay: force() sets trace_decode_token_ids, which v0.32.0 refuses without it (Model Runner V2 only)
    return LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_model_len, seed=0,
               gpu_memory_utilization=a.gpu_mem, max_num_batched_tokens=a.batch_tokens, enable_trace_replay=True,
               kv_transfer_config={"kv_connector": "KvtInjectConnector", "kv_connector_module_path": "kvt_vllm.inject",
                                   "kv_role": "kv_both",
                                   "kv_connector_extra_config": {"log": str(root / "gate_connector.jsonl")}},
               **ENGINE_KW)


def _params(**kw: Any) -> Any:
    from vllm import SamplingParams

    return SamplingParams(**kw)


def _kv(root: Path, sub: str, q: dict[str, Any], n_ctx: int | None = None) -> dict[str, Any]:
    return {"kvt_kv": str((root / sub / q["kv"]).resolve()), "kvt_n_ctx": int(n_ctx or q["n_ctx"]),
            "kvt_row": f"{sub}:{q['row_id']}"}


def gate_layout(llm: Any, root: Path, tokens: int) -> dict[str, Any]:
    """(a): vLLM's own prefill cache vs GLM-5.3's HF cache (model-level agreement), and the HF cache injected then
    read back (writer round trip), on each item's first ``tokens`` positions."""
    from vllm.inputs import TokensPrompt

    reqs = read_jsonl(root / "native" / "requests.jsonl")
    dump = root / "dumps"
    dump.mkdir(exist_ok=True)
    report: dict[str, Any] = {}
    for q in reqs.values():
        m = min(tokens, int(q["n_ctx"]))
        prompt = TokensPrompt(prompt_token_ids=list(q["prompt_ids"][:m + 1]))
        tag = q["row_id"].replace("|", "_")
        own, back = dump / f"{tag}.vllm.safetensors", dump / f"{tag}.back.safetensors"
        p1 = _params(max_tokens=1, temperature=0.0,
                     extra_args={"kv_transfer_params": {"kvt_dump": str(own), "kvt_dump_n": m}})
        p2 = _params(max_tokens=1, temperature=0.0, extra_args={"kv_transfer_params": {
            **_kv(root, "native", q, m), "kvt_dump": str(back), "kvt_dump_n": m}})
        llm.generate([prompt], [p1], use_tqdm=False)
        llm.generate([prompt], [p2], use_tqdm=False)
        ref = L.KvFile(root / "native" / q["kv"])
        report[q["row_id"]] = {"tokens": m, "vllm_prefill_vs_hf": compare_files(L.KvFile(own), ref, m),
                               "injected_read_back_vs_hf": compare_files(L.KvFile(back), ref, m)}
    (root / "gate_a.json").write_text(json.dumps(report, indent=1))
    return report


def sample(llm: Any, root: Path, steps: int) -> dict[str, list[int]]:
    """``steps`` tokens per mapped row from the mapped cache injected (T = 1, the row's seed, no stop)."""
    from vllm.inputs import TokensPrompt

    reqs = list(read_jsonl(root / "map" / "requests.jsonl").values())
    params = [_params(temperature=1.0, top_p=1.0, seed=int(q["seed"]), max_tokens=steps, ignore_eos=True,
                      extra_args={"kv_transfer_params": _kv(root, "map", q)}) for q in reqs]
    outs = llm.generate([TokensPrompt(prompt_token_ids=list(q["prompt_ids"])) for q in reqs], params, use_tqdm=False)
    forced = {q["row_id"]: list(o.outputs[0].token_ids) for q, o in zip(reqs, outs, strict=True)}
    (root / "forced.json").write_text(json.dumps(forced))
    return forced


def force(llm: Any, root: Path, forced: dict[str, list[int]]) -> None:
    """Teacher-forced decode of ``forced`` per vLLM arm: the forced token's log-prob and the top-20 per step
    (raw logits' log-softmax) -> ``<arm>.pt``."""
    from vllm.inputs import TokensPrompt

    reqs = list(read_jsonl(root / "map" / "requests.jsonl").values())
    subs = {sub: read_jsonl(root / sub / "requests.jsonl") for sub in ARMS.values() if sub}
    for arm, sub in ARMS.items():
        prompts, params = [], []
        for q in reqs:
            f = forced[q["row_id"]]
            kv = None if sub is None else {"kv_transfer_params": _kv(root, sub, subs[sub][q["row_id"]])}
            prompts.append(TokensPrompt(prompt_token_ids=list(q["prompt_ids"])))
            params.append(_params(temperature=1.0, max_tokens=len(f), ignore_eos=True, logprobs=TOPK,
                                  trace_decode_token_ids=list(f), seed=0, extra_args=kv))
        outs = llm.generate(prompts, params, use_tqdm=False)
        got = {}
        for q, o in zip(reqs, outs, strict=True):
            c, f = o.outputs[0], forced[q["row_id"]]
            if list(c.token_ids) != f:
                raise SystemExit(f"{arm} {q['row_id']}: trace tokens not followed")
            ids = torch.full((len(f), TOPK), -1, dtype=torch.long)
            lp = torch.full((len(f), TOPK), float("-inf"))
            fl = torch.empty(len(f))
            for j, step in enumerate(c.logprobs):
                d = {int(t): float(v.logprob) for t, v in step.items()}
                fl[j] = d[f[j]]
                top = sorted(d.items(), key=lambda kv_: -kv_[1])[:TOPK]
                ids[j, :len(top)] = torch.tensor([t for t, _ in top])
                lp[j, :len(top)] = torch.tensor([v for _, v in top])
            got[q["row_id"]] = {"forced": fl, "top_ids": ids, "top_logp": lp}
        torch.save(got, root / f"{arm}.pt")
        print(f"{arm}: {len(got)} rows -> {root / f'{arm}.pt'}", flush=True)


# ------------------------------------------------------------------------------------------------- compare
def coarse_kl(top_ids: torch.Tensor, top_logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """Per-step KL(p || ref) on p's top-k tokens plus one bucket for the rest: a lower bound of the full KL (the
    same estimator for every arm). ``ref_logp`` = full-vocab log-probs [K, V]."""
    p = top_logp.exp()
    q = ref_logp.float().gather(1, top_ids.clamp_min(0)).exp() * (top_ids >= 0)
    rest_p, rest_q = (1 - p.sum(1)).clamp_min(1e-12), (1 - q.sum(1)).clamp_min(1e-12)
    body = (p * (top_logp - q.clamp_min(1e-30).log())).nan_to_num(0.0).sum(1)
    return body + rest_p * (rest_p.log() - rest_q.log())


def compare(root: Path) -> dict[str, Any]:
    """Gates (b), (c) and the injection count (d) from the saved arms; (a) from ``gate_a.json``."""
    v = {arm: torch.load(root / f"{arm}.pt") for arm in ARMS}
    k = {arm: torch.load(root / f"kvt_{arm}.pt") for arm in ("map", "native")}
    forced = {r: torch.tensor(f) for r, f in json.loads((root / "forced.json").read_text()).items()}
    out: dict[str, Any] = {"rows": {}}
    agg: dict[str, list[float]] = {}
    for rid, f in forced.items():
        row: dict[str, float] = {}
        nat, inj = v["vllm_native"][rid], v["vllm_inj_native"][rid]
        row["b_top1_agree"] = float((nat["top_ids"][:, 0] == inj["top_ids"][:, 0]).float().mean())
        row["b_mean_abs_dlogp"] = float((nat["forced"] - inj["forced"]).abs().mean())
        kn, km = k["native"][rid].float(), k["map"][rid].float()
        n = min(len(f), kn.shape[0])
        kvt_nat_f = kn[:n].gather(1, f[:n, None])[:, 0]
        row["b_base_kvt_vs_vllm_native_abs_dlogp"] = float((kvt_nat_f - nat["forced"][:n]).abs().mean())
        row["b_base_kvt_vs_vllm_native_top1"] = float((kn[:n].argmax(1) == nat["top_ids"][:n, 0]).float().mean())
        mp = v["vllm_inj_map"][rid]
        row["c_kl_vllm_map_vs_kvt_map"] = float(coarse_kl(mp["top_ids"][:n], mp["top_logp"][:n], km[:n]).mean())
        row["c_kl_vllm_native_vs_kvt_native"] = float(coarse_kl(nat["top_ids"][:n], nat["top_logp"][:n],
                                                                kn[:n]).mean())
        row["c_top1_vllm_map_vs_kvt_map"] = float((km[:n].argmax(1) == mp["top_ids"][:n, 0]).float().mean())
        out["rows"][rid] = row
        for key, val in row.items():
            agg.setdefault(key, []).append(val)
    out["mean"] = {key: sum(vals) / len(vals) for key, vals in agg.items()}
    m = out["mean"]
    out["verdicts"] = {
        "b_top1>=0.97": m["b_top1_agree"] >= 0.97,
        "b_dlogp<=kvt_native_gap": m["b_mean_abs_dlogp"] <= m["b_base_kvt_vs_vllm_native_abs_dlogp"],
        "c_kl_map<=2x_native_gap": m["c_kl_vllm_map_vs_kvt_map"] <= 2 * m["c_kl_vllm_native_vs_kvt_native"] + 1e-3}
    gate_a = root / "gate_a.json"
    if gate_a.exists():
        a = json.loads(gate_a.read_text())
        out["a"] = {rid: {"prefill_latent_kpe<=1e-2": max(r["vllm_prefill_vs_hf"]["latent"],
                                                          r["vllm_prefill_vs_hf"]["k_pe"]) <= 1e-2,
                          "prefill_index<=3e-2": r["vllm_prefill_vs_hf"].get("index", 0) <= 3e-2,
                          "read_back_mla_exact": max(r["injected_read_back_vs_hf"]["latent_worst"],
                                                     r["injected_read_back_vs_hf"]["k_pe_worst"]) == 0.0,
                          "read_back_index<=3e-2": r["injected_read_back_vs_hf"].get("index_worst", 0) <= 3e-2}
                    for rid, r in a.items()}
    log = root / "gate_connector.jsonl"
    if log.exists():
        recs = [json.loads(x) for x in log.read_text().splitlines() if x.strip()]
        out["d_injected_plus_local_eq_n_ctx"] = all(r["local"] + r["injected"] == r["n_ctx"] for r in recs)
        out["d_records"] = len(recs)
    (root / "gates.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("layout", "sample", "force", "all", "compare"))
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--model", help="local GLM-5.3 snapshot directory")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-model-len", type=int, default=204800)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--batch-tokens", type=int, default=16384, help="max_num_batched_tokens (gate (a) dumps fit one)")
    ap.add_argument("--layout-tokens", type=int, default=8192)
    ap.add_argument("--steps", type=int, default=256)
    a = ap.parse_args(argv)
    root = a.dir
    if a.mode == "compare":
        print(json.dumps(compare(root), indent=1))
        return 0
    if a.layout_tokens >= a.batch_tokens:
        raise SystemExit("--layout-tokens must be < --batch-tokens (a dump reads one step's writes)")
    llm = engine(a, root)
    if a.mode in ("layout", "all"):
        print(json.dumps(gate_layout(llm, root, a.layout_tokens), indent=1), flush=True)
    if a.mode in ("sample", "all"):
        sample(llm, root, a.steps)
    if a.mode in ("force", "all"):
        force(llm, root, {k: list(v) for k, v in json.loads((root / "forced.json").read_text()).items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
