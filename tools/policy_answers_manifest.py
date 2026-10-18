"""manifest.json for a shared policy-answer cache dir (/workspace/lambda_OT/kvt/policy_answers/<model>/cap<N>/, the
convention agreed 2026-10-17): the dir holds kvt policy-store JSONs byte-identical to what
kvt.distill.policy_continuations writes (one per thinking group, `<model>-c<cap>-stop-n<rows>-<hash>.json`), so a fit
with KVT_POLICY_STORE pointing at a local copy gets cache hits. Run on the files in the LOCAL store, then copy the
store files + manifest to /workspace with ONE writer.

    python tools/policy_answers_manifest.py --rc /root/bs/rc/bigsmall_gen16k.json --prefill 8B --sampler 8B \\
        --out /root/bs/answers/cap16384 [--truncated-from cap16384]

Copies the run config's store files into --out and writes --out/manifest.json. Row order inside each store file = the
fit's index order (train = corpus rows n_heldout.., then held-out = corpus rows 0..n_heldout-1), restricted to the
file's thinking group; ``row_ids`` lists the corpus row ids in file order and ``row_corpus_index`` their corpus
positions (so corpus order is recoverable)."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: list[str] | None = None) -> int:
    from truncate_policy_store import fit_inputs

    from kvt.chat import for_tokenizer
    from kvt.reasoning_corpus import CORPORA, parse_data, selfstudy_rows
    from kvt.registry import load_tokenizer, resolve

    ap = argparse.ArgumentParser()
    ap.add_argument("--rc", required=True)
    ap.add_argument("--prefill", default="8B")
    ap.add_argument("--sampler", default="8B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--truncated-from", default=None)
    ap.add_argument("--note", default=None, help="free-text provenance note (e.g. 'generated at cap 1024 (not truncated)')")
    a = ap.parse_args(argv)
    tok = load_tokenizer(a.prefill)
    fi = fit_inputs(a.rc, a.prefill, a.sampler, tok)
    d = fi["d"]
    name = parse_data(d.data)[0]
    n_tr, n_he = fi["n_train"], fi["n_heldout"]
    rows = selfstudy_rows(name, n_tr + n_he, None)
    order = list(range(n_he, n_he + n_tr)) + list(range(n_he))  # fit index -> corpus position
    assert [bool(rows[c]["thinking"]) for c in order] == [bool(t) for t in fi["thinking"]], "thinking flags differ"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files, sampling, cap = [], {}, None
    for r in fi["reqs"]:
        src = r["path"]
        data = src.read_bytes()
        rec = json.loads(data)
        conts = rec["continuations"]
        assert len(conts) == len(r["idx"]) and rec["cont_len"] == r["cap"]
        dst = out / src.name
        if not dst.exists() or dst.read_bytes() != data:
            shutil.copyfile(src, dst)
        lens = sorted(map(len, conts))
        stop = set(rec["stop"])
        capped = sum(1 for c in conts if len(c) >= r["cap"] and c[-1] not in stop)
        corpus_idx = [order[i] for i in r["idx"]]
        files.append({"name": src.name, "sha256": hashlib.sha256(data).hexdigest(), "rows": len(conts),
                      "thinking": bool(r["flag"]), "cont_len": r["cap"], "cap_hit_rate": round(capped / len(conts), 4),
                      "len_p50": lens[len(lens) // 2], "len_p90": lens[min(len(lens) - 1, int(len(lens) * .9))],
                      "stats": rec.get("stats"), "item_keys": "fit index (str), item_seed(0, item_key)",
                      "row_ids": [rows[c]["id"] for c in corpus_idx], "row_corpus_index": corpus_idx,
                      "truncated_from": rec.get("truncated_from")})
        sampling["thinking_on" if r["flag"] else "thinking_off"] = rec["sampling"]
        cap = d.continuation_len
    try:
        commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = None
    try:
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        gpu = None
    man = {"model": a.sampler, "model_id": resolve(a.sampler).model_id, "model_rev": resolve(a.sampler).revision,
           "pair_independent": True, "corpus": d.data, "corpus_version": "v1", "corpus_sha256": CORPORA[name]["rev"],
           "n_rows": n_tr + n_he, "n_train_rows": n_tr, "n_heldout_rows": n_he,
           "row_order": "per file: fit index order [*train = corpus rows n_heldout.., *held-out = corpus rows "
                        "0..n_heldout-1] restricted to the file's thinking group; row_ids / row_corpus_index give "
                        "corpus ids / positions in file order",
           "cap": cap, "cap_note": "continuation cap incl. the chat tail; per-file cont_len = cap - len(tail)",
           "prompt_cap": d.distill_seq_len - d.continuation_len,
           "thinking_flags_source": "kvt/generic_data.py THINKING", "seed_rule": "item_seed(seed=0, str(fit index))",
           "sampling": sampling, "chat_family": for_tokenizer(tok).family,
           # False (ERNIE-4.5): no thinking mode -- both thinking groups are the plain turn, non-thinking sampling
           "thinking_toggle": for_tokenizer(tok).supports_thinking, "store_files": files, "git_commit": commit, "gpu": gpu,
           "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "truncated_from": a.truncated_from, "note": a.note, "generator": "kvt.distill.mixed_thinking_turns / policy_continuations",
           "reproducibility": "GPU sampling is not bitwise reproducible; same streams / distribution"}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    for f in files:
        print(f"{f['name']}: rows {f['rows']} thinking {f['thinking']} cap-hit {f['cap_hit_rate']} p50 {f['len_p50']} "
              f"p90 {f['len_p90']}")
    print(f"wrote {out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
