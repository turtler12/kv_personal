"""Verify exact paired inputs and summarize fresh Plato key TTFT measurements."""

import argparse
import json
from pathlib import Path

from scripts.inkling_plato_latency import read, save, sha


def report(root):
    assert read(root / "status.json")["state"] == "complete"
    preparation = read(root / "prepared.json")
    assert preparation["selection_sha256"] == sha(root / "selection.json")
    results = []
    for length in (131072, 262144):
        out = root / str(length)
        assert sha(out / "runtime-only.json") == preparation["input_sha256"][str(length)]
        bundle = read(out / "runtime-only.json")
        jobs = {j["uid"]: j for j in bundle["plan"]["items"] if j["declared_window"] == length}
        native = out / "stock-small" / str(length)
        mapped = out / "profiles" / str(length)
        assert read(native / "outcome.json")["status"] == "complete"
        assert read(mapped / "outcome.json")["status"] == "complete"
        ns = read(native / "summary.json")
        ms = read(mapped / "measurements/summary.json")
        assert len(ns["rows"]) == len(ms["records"]) == len(jobs) == 3
        nr = {r["uid"]: r for r in ns["rows"]}
        assert set(nr) == set(jobs) == {r["uid"] for r in ms["records"]}
        pairs = []
        for ref in ms["records"]:
            assert ref["arm"] == "timing"
            row = read(mapped / "measurements" / ref["file"])
            uid = row["uid"]
            expected = jobs[uid]["boundary"]["input_ids_sha256"]
            assert row["status"] == "ok" and nr[uid]["engine_prefill_verified"]
            assert row["original_input_ids_sha256"] == nr[uid]["original_input_ids_sha256"] == expected
            assert row["selective"]["donor_input_ids_sha256"] == bundle["freeze"][uid]["donor"]
            assert row["compact_input_ids_sha256"] == bundle["freeze"][uid]["receiver"]
            assert row["memory"]["native_evidence_spans"] == bundle["freeze"][uid]["spans"]
            assert row["client_ttft_ms"] > 0 and nr[uid]["client_ttft_ms"] > 0
            pairs.append(
                dict(
                    uid=uid,
                    original_input_ids_sha256=expected,
                    native_ttft_ms=nr[uid]["client_ttft_ms"],
                    candidate_ttft_ms=row["client_ttft_ms"],
                    mapping_ms=row["mapping_wall_ms"],
                    candidate_raw=ref["file"],
                )
            )
        n = sum(r["native_ttft_ms"] for r in pairs)
        m = sum(r["candidate_ttft_ms"] for r in pairs)
        results.append(
            dict(
                window=length,
                n=3,
                native_mean_seconds=n / 3000,
                candidate_mean_seconds=m / 3000,
                speedup=n / m,
                pairs=pairs,
            )
        )
    value = dict(
        verified=True,
        preparation=preparation,
        selection=read(root / "selection.json"),
        quality_gate=read(root / "quality-gate.json"),
        cells=results,
        timing="Fresh native engine then fresh donor/receiver engines; no synthetic warmup; cold prompts; first request included",
        candidate_identity="Original mapper checkpoint with selection-bound post-projection BF16 key scaling; patched implementation hashes in preparation",
    )
    save(root / "verified-summary.json", value)
    print(json.dumps([{k: v for k, v in c.items() if k != "pairs"} for c in results], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    report(parser.parse_args().root)
