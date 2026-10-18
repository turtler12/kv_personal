"""Generate-only: a receiver's OWN natural turns for a natural-policy chat stage 2 (1017 receiver-size study), through
the fit's code path, then a manifest; nothing is trained.

    KVT_POLICY_STORE=/root/rs/policy_cont python tools/gen_policy_answers.py gen --rc rc-8660e1807241.json --model 32B \\
        [--prefill 1.7B] [--device cuda:0] [--limit N]
    python tools/policy_answers_manifest.py --rc rc-8660e1807241.json --prefill 1.7B --sampler 32B \
        --out /root/rs/answers/32B/cap1024      # the shared-cache manifest.json (format agreed with big->small)

``gen``: kvt.distill.mixed_thinking_turns(model=<M>) -- the SAME call distill_artifact makes (the same prompts / rows /
order, per-row seeded streams item_seed(0, str(i)) with i = the fit index, the same sampling per thinking flag, the
same stop ids and cap = continuation - len(tail)) -- so the store files land under exactly the keys a ``kvt learn
--decode <M> --run-config <rc>`` fit looks up (KVT_POLICY_STORE) and the fit generates nothing. A group whose file is
already present is reused, not re-sampled. Then the fit's own lookup is re-run with model=None (a miss would raise
instead of sampling) and a generation record ``gen-<M>.json`` (wall time, peak GPU memory, slots, per-file stats and
row ids) is written next to the store files (KVT_POLICY_STORE).

Non-Qwen pairs (1018): the same run config, e.g. ``gen --rc sweeps/1017_receiver_sup1k.json --model ernie-21B
--prefill ernie-0.3B``; the chat family (kvt.chat) is read off the prefill tokenizer: prompts re-wrapped in its markup
(kvt.reasoning_corpus.selfstudy_prompt_ids), its tails / stop ids, and for a family without a thinking toggle both
thinking groups are the plain turn with the non-thinking sampling (kvt.distill.mixed_thinking_requests); the manifest
records ``chat_family``.

``--limit N`` (GPU smoke only): the first N rows of each thinking group, written to whatever KVT_POLICY_STORE says
(use a scratch dir); its keys differ from the full set's (other prefixes), so it can never be mistaken for it.

The shared cache's manifest.json (/workspace/lambda_OT/kvt/policy_answers/<M>/cap<N>/) is written by
tools/policy_answers_manifest.py (one format for every session); copy that dir to /workspace with ONE writer.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def fit_index_to_row(i: int, n_train: int, n_heldout: int) -> int:
    """Fit index ([*train, *held-out], kvt.reasoning_corpus.distill_docs) -> corpus row id (held-out = rows[:n_heldout],
    train = rows[n_heldout:n_heldout + n_train])."""
    if not 0 <= i < n_train + n_heldout:
        raise IndexError(i)
    return n_heldout + i if i < n_train else i - n_train


def limited(fi: dict, limit: int) -> dict:
    """The first ``limit`` rows of each thinking group (smoke): prompts / flags restricted to those fit indices, in
    fit order (row i keeps its stream name str(i) only if the subset is a prefix; it is a smoke, keys differ anyway)."""
    keep = sorted(i for r in fi["reqs"] for i in r["idx"][:limit])
    return {**fi, "prompts": [fi["prompts"][i] for i in keep], "thinking": [fi["thinking"][i] for i in keep],
            "keep": keep}


def manifest(fi: dict, model: str, *, wall_s: float | None, gpu: str, limit: int | None, chat_family: str) -> dict:
    from kvt.distill import natural_policy_stats
    from kvt.generic_data import THINKING
    from kvt.reasoning_corpus import CORPORA, parse_data
    from kvt.registry import resolve

    d = fi["d"]
    name = parse_data(d.data)[0]
    n_tr, n_he = fi["n_train"], fi["n_heldout"]
    files = []
    for r in fi["reqs"]:
        p = Path(r["path"])
        rec = json.loads(p.read_text())
        conts, stop = rec["continuations"], set(rec["stop"])
        assert rec["decode"] == model and rec["cont_len"] == r["cap"] and rec["seed"] == 0, p
        assert rec["sampling"] == r["sampling"] and len(conts) == len(r["idx"]), p
        st = natural_policy_stats(conts, r["cap"], stop)
        files.append({"name": p.name, "sha256": _sha(p), "rows": len(conts), "thinking": r["flag"], "cap": r["cap"],
                      "cap_hit_rate": round(st["capped"] / max(1, st["n"]), 4), "len_p50": st["len_p50"],
                      "len_p90": st["len_p90"], "supervised_turn_tokens": sum(map(len, conts)),
                      "row_ids": [fit_index_to_row(i, n_tr, n_he) for i in r["idx"]] if limit is None else None,
                      "fit_index": r["idx"], "stats": st, "truncated_from": rec.get("truncated_from")})
    pin = resolve(model)
    import torch
    import transformers

    return {
        "model": model, "model_id": pin.model_id, "model_rev": pin.revision,
        "corpus": d.data, "corpus_version": "v1" if name == "generic-selfstudy" else name,
        "corpus_sha256": CORPORA[name]["rev"], "n_rows": n_tr + n_he, "n_train": n_tr, "n_heldout": n_he,
        "file_order": "fit index order: train = corpus rows n_heldout..n_heldout+n_train-1, then held-out = corpus "
                      "rows 0..n_heldout-1; see store_files[].row_ids (corpus row ids in file order)",
        "continuation": d.continuation_len,
        "cap": "per thinking group: continuation - len(chat tail) (store_files[].cap); a turn ends at a chat stop id "
               "(kept) or at the cap",
        "thinking_flags_source": "kvt/generic_data.py THINKING " + json.dumps(THINKING, sort_keys=True),
        "seed_rule": "row at fit index i samples from kvt.reason.item_seed(0, str(i)) (kvt.distill.mixed_thinking_turns"
                     " -> policy_continuations); tokens do not depend on batch / slots (up to bf16 numerics)",
        # per thinking group, as sampled (kvt.distill.mixed_thinking_requests): Qwen3 SAMPLING / SAMPLING_NOTHINK; a
        # family without a thinking toggle (ERNIE-4.5) serves both groups as the plain turn with SAMPLING_NOTHINK
        "sampling": {("thinking_on" if r["flag"] else "thinking_off"): r["sampling"] for r in fi["reqs"]},
        "chat_family": chat_family,
        "derived_from_run_config": f"rc-{fi['rc'].run_hash()}",
        "store_files": files, "limit": limit,
        "git_commit": _git_commit(), "gpu": gpu, "torch": torch.__version__, "transformers": transformers.__version__,
        "policy_slots": os.environ.get("KVT_POLICY_SLOTS"), "policy_compile": os.environ.get("KVT_POLICY_COMPILE"),
        "generation_wall_s": wall_s,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "truncated_from": None,
    }


def cmd_gen(a: argparse.Namespace) -> int:
    import torch
    from truncate_policy_store import fit_inputs

    from kvt.chat import for_tokenizer
    from kvt.distill import mixed_thinking_requests, mixed_thinking_turns, policy_store_path
    from kvt.registry import load_model, load_tokenizer

    store = os.environ.get("KVT_POLICY_STORE")
    if not store:
        raise SystemExit("set KVT_POLICY_STORE (a local dir)")
    tok = load_tokenizer(a.prefill)
    fmt = for_tokenizer(tok)  # the chat family of the prompts / tails / stop ids (kvt.chat; ERNIE pairs: ernie4_5)
    fi = fit_inputs(a.rc, a.prefill, a.model, tok)
    if a.limit is not None:
        fi = limited(fi, a.limit)
        tails, reqs = mixed_thinking_requests(tok, fi["prompts"], fi["thinking"], fi["d"].continuation_len)
        for r in reqs:
            r["path"] = policy_store_path(a.model, r["prefixes"], r["cap"], seed=0, sampling=r["sampling"],
                                          stop_ids=r["stop_ids"], item_keys=r["item_keys"])
        fi = {**fi, "reqs": reqs, "tails": tails}
    print(f"[gen] {a.model}: {len(fi['prompts'])} prompts (limit {a.limit}), continuation {fi['d'].continuation_len}, "
          f"chat family {fmt.family}, store {store}", flush=True)
    for r in fi["reqs"]:
        print(f"  thinking={r['flag']}: {len(r['idx'])} rows cap {r['cap']} {r['sampling']} -> {Path(r['path']).name} "
              f"({'present' if Path(r['path']).exists() else 'missing'})", flush=True)
    t0 = time.time()
    model = load_model(a.model, device=a.device, dtype="bfloat16").model.eval()
    from kvt.decode import layer_devices

    # a device_map receiver (mistral-128B): the peak is summed over its GPUs (kvt.reason.generate decodes eagerly there)
    devs = sorted({d for d in layer_devices(model) if d.type == "cuda"}, key=str) or [torch.device(a.device)]
    for d in devs:
        torch.cuda.reset_peak_memory_stats(d)
    tails, pol = mixed_thinking_turns(model, a.model, tok, fi["prompts"], fi["thinking"], fi["d"].continuation_len)
    wall = time.time() - t0
    peak = sum(torch.cuda.max_memory_allocated(d) for d in devs) / 2**30
    assert tails == fi["tails"] and len(pol) == len(fi["prompts"])
    del model
    torch.cuda.empty_cache()
    # the fit's own lookup, model=None: a store miss raises instead of sampling
    tails2, pol2 = mixed_thinking_turns(None, a.model, tok, fi["prompts"], fi["thinking"], fi["d"].continuation_len)
    assert tails2 == tails and pol2 == pol, "store read-back differs from the generated turns"
    print(f"[gen] fit lookup (model=None): {len(pol2)} turns from the store, no generation; wall {wall:.0f}s, "
          f"peak {peak:.1f} GiB", flush=True)
    gpu = torch.cuda.get_device_name(a.device)
    man = manifest(fi, a.model, wall_s=round(wall, 1), gpu=gpu, limit=a.limit, chat_family=fmt.family)
    man["peak_gpu_gib"] = round(peak, 2)
    if len(devs) > 1:
        man["gpus"] = len(devs)
    out = Path(store) / (f"gen-{a.model}.json" if a.limit is None else f"gen-{a.model}-limit{a.limit}.json")
    out.write_text(json.dumps(man, indent=1))
    for f in man["store_files"]:
        print(f"  {f['name']}: thinking={f['thinking']} rows {f['rows']} cap {f['cap']} cap-hit {f['cap_hit_rate']:.1%}"
              f" p50 {f['len_p50']} p90 {f['len_p90']} loops {f['stats']['loops']}", flush=True)
    print(f"[gen] wrote {out}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen"])
    ap.add_argument("--rc", required=True, help="run config JSON of the natural-policy stage 2 (e.g. sup1k)")
    ap.add_argument("--model", required=True, help="the receiver (decode model) that samples its own turns")
    ap.add_argument("--prefill", default="1.7B", help="the fit's source model (its tokenizer draws the prompts)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None, help="GPU smoke: first N rows per thinking group")
    a = ap.parse_args(argv)
    return cmd_gen(a)


if __name__ == "__main__":
    raise SystemExit(main())
