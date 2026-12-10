"""CPU-only positional sensitivity of held native continuation queries.

This is not a reconstruction of independent-block hidden states or answer quality.
Native queries are frozen. Removing tau from already rounded q/bias is an
arithmetic counterfactual, not a bit-exact inversion of the attention prologue.
"""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import torch


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tau(position):
    return 1 + .1 * math.log(max((position + 1) / 8192, 1))


def bias_at(record, index, keys):
    rows = record["bias_rows"][index].float()
    position = int(record["positions"][index])
    origin = int(record["bias_key_origins"][index])
    distance = position - keys
    selected = rows[:, (keys - origin).clamp(0, rows.shape[-1] - 1)]
    return selected.masked_fill(~((distance >= 0) & (distance < rows.shape[-1] - 256))[None], 0).masked_fill(
        (distance < 0)[None], -torch.inf)


def attention(q, k, v, bias, sinks):
    logits = q @ k.T / math.sqrt(k.shape[-1]) + bias
    logp = torch.cat((logits, sinks[:, None]), -1).log_softmax(-1)
    return logp, logp[:, :-1].exp() @ v


def nmse(a, b):
    return float((a - b).square().sum() / b.square().sum().clamp_min(1e-8))


def counterfactual(record, index, keys, head, body_start):
    original = bias_at(record, index, keys)
    rebased = original.clone()
    position = int(record["positions"][index])
    physical_query = head + position - body_start
    # The native relative-query projection can be indexed by distance. These
    # synthetic positions retrieve the bias for the compressed opening distance.
    synthetic = position - (physical_query - torch.arange(head))
    rebased[:, :head] = bias_at(record, index, synthetic)
    return original, rebased


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    manifest = json.loads((args.data / "manifest.json").read_text())
    docs = [d for d in manifest["docs"] if d["split"] == "calibration"]
    rows, sources, replay = [], [], []
    args.output.mkdir(parents=True, exist_ok=False)
    for doc in docs:
        dense, query = args.data / doc["dense"]["file"], args.data / doc["query_shards"][args.rank]["file"]
        assert sha(dense) == doc["dense"]["sha256"] and sha(query) == doc["query_shards"][args.rank]["sha256"]
        data = torch.load(dense, map_location="cpu", weights_only=True, mmap=True)
        captured = torch.load(query, map_location="cpu", weights_only=True, mmap=True)
        assert data["uid"] == captured["uid"].split("/capture/")[0] == doc["id"] and captured["rank"] == args.rank
        assert data["prompt_sha256"] == captured["input_ids_sha256"]
        sources.append(dict(uid=doc["id"], dense=doc["dense"], query=doc["query_shards"][args.rank]))
        for bank, visit in enumerate(range(5, 48, 6)):
            r = captured["visits"][visit]
            index = len(r["positions"]) - 1
            position, head = int(r["positions"][index]), int(data["head_length"])
            q, sinks, target = r["q"][index].float(), r["sinks"][index].float(), r["target"][index].float()
            y = data["y"][:, 2 * bank:2 * bank + 2, args.rank * 128:(args.rank + 1) * 128].float()
            _, native = attention(q, y[:, 0], y[:, 1], bias_at(r, index, torch.arange(len(y))), sinks)
            error = nmse(native, target)
            assert math.isfinite(error) and error < .0025, "native query replay failed"
            replay.append(error)
            for body_rows in (256, 768, 1152):
                start = max(head, position + 1 - body_rows)
                keys = torch.cat((torch.arange(head), torch.arange(start, position + 1)))
                correct, rebased = counterfactual(r, index, keys, head, start)
                k, v = y[keys, 0], y[keys, 1]
                log_ref, ref = attention(q, k, v, correct, sinks)
                base = dict(uid=doc["id"], visit=visit, rank=args.rank, query_position=position,
                            prompt_tokens=len(y), tau=tau(position), body_rows=position + 1 - start,
                            native_replay_nmse=error, subset_vs_full_native_nmse=nmse(ref, native),
                            reference_head_mass=float(log_ref[:, :head].exp().sum(-1).mean()))
                variants = {}
                for name, scale, bias in (("tau_only", tau(position), correct),
                                          ("opening_gap_only", 1., rebased),
                                          ("both", tau(position), rebased)):
                    logp, out = attention(q / scale, k, v, bias / scale, sinks)
                    p = log_ref.exp()
                    kl = torch.where(p > 0, p * (log_ref - logp), 0).sum(-1).mean()
                    variants[name] = dict(output_nmse=nmse(out, ref), kl=float(kl),
                                          head_mass=float(logp[:, :head].exp().sum(-1).mean()))
                rows.append(dict(**base, variants=variants))
        print(doc["id"], len(y), "native replay", max(replay[-8:]), flush=True)
    buckets = defaultdict(list)
    for row in rows:
        length = row["prompt_tokens"]
        bucket = "<=2K" if length <= 2048 else "2K–4K" if length <= 4096 else "4K–8K" if length <= 8192 else ">8K"
        buckets[(bucket, row["body_rows"])].append(row)
    aggregates = [dict(bucket=k[0], body_rows=k[1], observations=len(v),
                       documents=len({r["uid"] for r in v}),
                       mean_tau=sum(r["tau"] for r in v) / len(v),
                       variants={name: {metric: sum(r["variants"][name][metric] for r in v) / len(v)
                                        for metric in ("output_nmse", "kl", "head_mass")}
                                 for name in ("tau_only", "opening_gap_only", "both")}) for k, v in buckets.items()]
    result = dict(complete=True, diagnostic_only=True, rank=args.rank, calibration_documents=len(docs),
                  source_manifest_sha256=sha(args.data / "manifest.json"), source_code_sha256=sha(Path(__file__)),
                  max_native_replay_nmse=max(replay), rows=rows, aggregates=aggregates, sources=sources,
                  analytic_tau={str(n): tau(n - 1) for n in (8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)},
                  caveats=["Frozen native continuation queries, not independent-block prefill queries.",
                           "Tau inversion after BF16 rounding is approximate; no output-quality claim.",
                           "Same native K/V subset in every positional comparison isolates arithmetic only.",
                           "Body lengths256/768/1152 are synthetic within-block phases, not additional captured queries.",
                           "All eight global visits on one TP rank; no claim about unobserved query heads."])
    (args.output / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    run(p.parse_args())
