"""Recompute endpoint acceptance from raw HTTP evidence and frozen questions."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def verify(path: Path, dataset_path: Path) -> dict:
    evidence = json.loads(path.read_text())
    dataset = json.loads(dataset_path.read_text())
    assert evidence["status"] == "complete", "benchmark incomplete"
    assert evidence["provenance"]["dataset_sha256"] == hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    gold = {(d["id"], i): q["answer"] for d in dataset["splits"]["test"] for i, q in enumerate(d["questions"])}
    assert len(gold) == 512
    seen = set()
    correct = {"normal": 0, "onetriangle": 0}
    hashes = set()
    for row in evidence["rows"]:
        key = (row["document_id"], row["question_index"])
        mode = row["mode"]
        assert (key, mode) not in seen
        seen.add((key, mode))
        response = row["response"]
        choice = response["choices"][0]
        observed = choice["message"]["content"].strip() == gold[key] and choice["finish_reason"] == "stop"
        assert observed == row["correct"]
        correct[mode] += observed
        usage = response["usage"]
        details = response["onetriangle"]
        assert details["mode"] == mode
        assert details["prompt_profile"] == "v4_context_query"
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
        assert usage["completion_tokens"] == len(details["token_ids"])
        forwards = details["target_forward_lengths"]
        assert len(forwards) == usage["completion_tokens"]
        assert all(n == 1 for n in forwards[1:])
        assert details["timing_ms"]["first_token"] > 0
        if mode == "onetriangle":
            assert details["prefill_boundary"] == "context"
            assert details["mapped_prefix_tokens"] == details["source_prefill_tokens"] == details["saved_target_prefill_tokens"] > 0
            assert forwards[0] == details["target_prompt_tokens"]
            assert details["mapped_prefix_tokens"] + forwards[0] == usage["prompt_tokens"]
            hashes.add(details["mapper"]["sha256"])
        else:
            assert forwards[0] == usage["prompt_tokens"]
            assert details["source_prefill_tokens"] == details["mapped_prefix_tokens"] == 0
    assert seen == {(key, mode) for key in gold for mode in correct}, "missing questions or modes"
    assert hashes == {"f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c"}
    measured = {}
    for requested in (4096, 8192, 16000):
        bucket = {}
        for mode in correct:
            rows = [r for r in evidence["latency"] if r["requested_tokens"] == requested and r["mode"] == mode]
            assert len(rows) == 3 and all(r.get("error") is None for r in rows)
            bucket[mode] = {
                "prompt_tokens": statistics.median(r["actual_prompt_tokens"] for r in rows),
                "internal_first_token_ms": statistics.median(r["response"]["onetriangle"]["timing_ms"]["first_token"] for r in rows),
                "client_full_response_ms": statistics.median(r["client_full_response_ms"] for r in rows),
                "correct": sum(r["correct"] for r in rows),
            }
        assert bucket["normal"]["prompt_tokens"] == bucket["onetriangle"]["prompt_tokens"]
        bucket["internal_first_token_speedup"] = bucket["normal"]["internal_first_token_ms"] / bucket["onetriangle"]["internal_first_token_ms"]
        measured[str(requested)] = bucket
    controls = evidence["controls"]
    checks = {
        "all_512_questions_each_mode": True,
        "usage_forward_boundary_and_mapper_identity": True,
        "mapped_accuracy_at_least_95_percent": correct["onetriangle"] / 512 >= .95,
        "mapped_within_5_points_of_native": (correct["normal"] - correct["onetriangle"]) / 512 <= .05,
        "all_recorded_controls_pass": all(r["passed"] for r in controls),
        "all_latency_calls_succeeded": True,
    }
    return {
        "schema": "onetriangle.endpoint-verification.v1",
        "evidence_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "checks": checks, "passed": all(checks.values()),
        "correct_out_of_512": correct, "latency": measured,
        "scope": "V4 synthetic operational QA only. Four-document causal controls; three timing repetitions per length. No general-chat equivalence claim.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("refusing to overwrite verification evidence")
    result = verify(args.evidence, args.dataset)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
