"""Collect immutable long/true in-place timing evidence without inferring quality.

Producer and per-rank receiver intervals overlap; they are diagnostics, never an
additive phase breakdown. Audit requests remain separate from measured latency.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from scripts.inkling_window2_speed_report import aggregate, file_sha, read


def receiver_identity(row):
    ranks = row["proof"]["ranks"]
    if len(ranks) != 8 or sorted(r["rank"] for r in ranks) != list(range(8)):
        raise ValueError("incomplete receiver rank receipts")
    for field in ("nonce", "request_id", "weight_index_sha256", "prefix_sha256"):
        if len({r[field] for r in ranks}) != 1:
            raise ValueError(f"receiver ranks disagree on {field}")
    if any(r["nonce"] != row["proof"]["nonce"] for r in ranks):
        raise ValueError("receiver nonce differs from request")
    return ranks[0]["weight_index_sha256"]


def load(roots):
    sources, audits, errors, warmups = [], [], [], []
    groups = defaultdict(list)
    for root in roots:
        root = Path(root)
        host = read(root / "ticket.json")["host"]
        sources.append(dict(path=str(root / "ticket.json"), sha256=file_sha(root / "ticket.json"), host=host))
        for path in sorted(root.glob("*-status.json")):
            status = read(path)
            if status.get("returncode", 0) or status.get("status") == "not_attempted_budget":
                errors.append(dict(path=str(path), sha256=file_sha(path), status=status))
        for path in sorted((root / "results").glob("*/summary.json")):
            summary = read(path)
            run = f"{root.name}/{path.parent.name}"
            sources.append(dict(path=str(path), sha256=file_sha(path), complete=summary.get("complete")))
            if summary.get("scope", "").startswith("native synchronous"):
                warmups.append(dict(run=run, warmup=summary.get("warmup"),
                                    scheduling=summary.get("native_chunk_tokens")))
                for item in sorted(path.parent.glob("*.json")):
                    row = read(item)
                    if "call_seconds" not in row:
                        continue
                    if row["status"] != "ok":
                        errors.append(dict(run=run, row=row))
                        continue
                    key = (run, "native-full", row["prompt_tokens"], "native", None, None, host)
                    groups[key].append(dict(uid=row["uid"], status="ok", seconds=row["call_seconds"],
                                            prompt_sha256=row["input_ids_sha256"], phases_seconds={}, raw=row))
                continue
            for row in summary.get("rows", []):
                if "ttft_ms" not in row:
                    continue
                weight = receiver_identity(row)
                identity = dict(weight_index_sha256=weight, recipe=row.get("recipe"),
                                source=row.get("source"), projection=row.get("projection"), arm=row["arm"])
                if row.get("audit_only"):
                    checks = [r["audit"] for r in row["proof"]["ranks"]]
                    compared = sum(r["compared"] for r in checks)
                    equal = sum(r["equal"] for r in checks)
                    audits.append(dict(run=run, identity=identity, uid=row["uid"], compared=compared,
                                       equal=equal, exact=all(r["compared"] == r["equal"] == 288 for r in checks),
                                       raw=row))
                    continue
                if any(r.get("audit") is not None for r in row["proof"]["ranks"]):
                    raise ValueError("unlabelled audit cannot enter measured latency")
                # A fixed suffix and recipe define a distinct cell. Never merge
                # half/quarter document tails or numerical projection variants.
                key = (run, row["arm"], row["original_tokens"], json.dumps(identity, sort_keys=True),
                       row["native_suffix"], row["small_native_prefix"], host)
                ranks = row["proof"]["ranks"]
                groups[key].append(dict(
                    uid=row["uid"], status="ok", seconds=row["ttft_ms"] / 1000,
                    prompt_sha256=row["original_input_ids_sha256"], phases_seconds={}, identity=identity,
                    overlapping_diagnostics_seconds=dict(
                        producer=row["producer_ms"] / 1000,
                        max_rank_patch=max(r["patch_ms"] for r in ranks) / 1000,
                        max_rank_wait_and_setup=max(r["wait_and_setup_ms"] for r in ranks) / 1000),
                    raw=row))
    cells = [dict(run=k[0], arm=k[1], original_tokens=k[2], identity=k[3],
                  native_suffix=k[4], small_native_prefix=k[5], host=k[6], **aggregate(rows))
             for k, rows in groups.items()]
    for cell in cells:
        controls = [c for c in cells if c["arm"] == "native-full"
                    and c["host"] == cell["host"]
                    and c["original_tokens"] == cell["original_tokens"]
                    and c["prompt_hashes"] == cell["prompt_hashes"]]
        best = min(controls, key=lambda c: c["median_seconds"]) if controls else None
        cell["fastest_exact_prompt_native"] = best["run"] if best else None
        cell["speedup"] = best["median_seconds"] / cell["median_seconds"] if best else None
        cell["sample_note"] = "single measured request; no confidence interval" if cell["n"] == 1 else "measured trials"
    return dict(scope="measured client TTFT; no extrapolation, answer-quality inference or additive phase claim",
                cells=cells, audits=audits, errors=errors, warmups=warmups, sources=sources,
                notes=["Producer and receiver intervals overlap and must not be stacked or summed.",
                       "Native generation excludes HTTP; transfer includes HTTP and request feature preparation.",
                       "State parity on short audit prompts does not establish long-context answer quality.",
                       "n=1 means one request, not necessarily first-use or cold-runtime latency."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = load(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
