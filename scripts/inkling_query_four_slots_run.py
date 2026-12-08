"""Frozen six-case four-slot experiment; no repeated selectors or control queries."""

import argparse
import fcntl
import json
from pathlib import Path

from scripts.inkling_confirmation_run import read, save, sha
from scripts.inkling_linked_screen import digest
from scripts.inkling_long_quality_runner import acquire
from scripts.inkling_query_likelihood_budget_run import SOURCE_RUNTIME
from scripts.inkling_query_likelihood_run import backup, wait_priority
from scripts.inkling_selective_timing_runner import run_profile


def prepare(config):
    from tokenizers import Tokenizer

    from kvt_vllm.inkling_query_four_slots import POLICY, SCOPE, repack
    from kvt_vllm.inkling_query_likelihood import selection

    root = Path(config["output"])
    original = read(root / "parent-runtime.json")
    assert digest(original) == SOURCE_RUNTIME
    tok = Tokenizer.from_file(str(Path(config["models"]) / "Mini/tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    jobs = {}
    freeze = {}
    audit = []
    for j in original["natural"]["plan"]["items"]:
        uid = j["uid"]
        before = selection(j, tok, original["shortlists"][uid], original["rerank_receipts"][uid])
        f = original["freeze"][uid]
        assert (
            digest(before["boundary"]["input_ids"]) == f["receiver"]
            and digest(before["selective"]["donor_input_ids"]) == f["donor"]
            and digest(before["replay"]["compressed_input_ids"]) == f["control"]
        )
        after = repack(before, tok)
        jobs[uid] = after
        assert max(len(after["boundary"]["input_ids"]), len(after["replay"]["compressed_input_ids"])) + 2048 <= 8192
        freeze[uid] = dict(f, receiver=digest(after["boundary"]["input_ids"]))
        audit.append(
            dict(
                uid=uid,
                original_input_ids_sha256=j["boundary"]["input_ids_sha256"],
                before_receiver=f["receiver"],
                after_receiver=freeze[uid]["receiver"],
                donor=f["donor"],
                control=f["control"],
                bins=after["memory"]["bins"],
                source_tokens=len(after["selective"]["donor_input_ids"]),
                receiver_tokens=len(after["boundary"]["input_ids"]),
                native_head_ids_unchanged=True,
                native_suffix_ids_unchanged=True,
                original_window=j["declared_window"],
            )
        )
    assert len(jobs) == 6
    bundle = dict(
        natural=original["natural"], freeze=freeze, windows=original["windows"], policy=POLICY, selected_jobs=jobs
    )
    declaration = dict(
        scope=SCOPE,
        parent_runtime_sha256=SOURCE_RUNTIME,
        policy=POLICY,
        checkpoints_unchanged=True,
        n=6,
        virtual_slots=4,
        source_pooling="4 contiguous length-balanced arithmetic means, exclude donor question",
        global_projection="same frozen per-visit ridge; FP32 accumulation, BF16 target",
        local_convolution="same baseline zero virtual rows; preserve retained native head and recompute exact suffix from16",
        generation=dict(max_tokens=2048, temperature=0, seed=42),
        new_mapped_answers=6,
        new_controls=0,
        new_native=0,
        new_selection=0,
        same_all_six_regardless_scores=True,
        no_serving_latency_claim=True,
        confirmation_release_authority=False,
        pre_forward_geometry=audit,
        runtime_sha256=digest(bundle),
        implementation=config["source_sha256"],
    )
    save(root / "runtime-only.json", bundle, exclusive=True)
    save(root / "predeclaration.json", declaration, exclusive=True)
    save(
        root / "quality-gate.json",
        dict(
            declaration_sha256=digest(declaration), scientific_gate_applied=False, confirmation_release_authority=False
        ),
    )
    return declaration


def run(config):
    root = Path(config["output"])
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, pin in config["source_sha256"].items():
            assert sha(Path(config["code"]) / name) == pin
        decl = read(root / "predeclaration.json")
        assert digest(decl) == config["declaration_sha256"]
        bundle = read(root / "runtime-only.json")
        assert digest(bundle) == decl["runtime_sha256"]
        backup(config)
        for w in [65536, 131072, 262144]:
            wait_priority(config)
            jobs = [j for j in bundle["natural"]["plan"]["items"] if j["declared_window"] == w]
            assert len(jobs) == 2
            cfg = dict(
                config,
                inputs=str(root / "runtime-only.json"),
                backend_module="kvt_vllm.inkling_query_four_slots",
                separate_profile_stores=True,
                panel_intent=dict(
                    planned_prompt_ids=[j["uid"] for j in jobs],
                    planned_native_controls=0,
                    planned_selective_requests=2,
                    planned_native_fallback_requests=0,
                    additional_native_head_captures=2,
                    bounded_donor_forwards=2,
                    planned_candidate_arm="four-slot-mapped",
                    max_donor_tokens=1024,
                    planned_answer_requests=2,
                    planned_timing_requests=0,
                ),
            )
            save(root / "status.json", dict(stage="queued_four_slot_answers", window=w))
            with acquire(config, root):
                wait_priority(config)
                run_profile(
                    cfg,
                    dict(length=w, small_kv_bytes=13 * 2**30, mini_kv_bytes=6 * 2**30, receiver_max_model_len=8192),
                    root,
                )
            assert read(root / "profiles" / str(w) / "outcome.json")["status"] == "complete"
            backup(config)
        save(
            root / "complete.json",
            dict(
                complete=True,
                n=6,
                new_mapped_answers=6,
                new_controls=0,
                new_native=0,
                new_selection=0,
                declaration_sha256=digest(decl),
                runtime_sha256=digest(bundle),
            ),
            exclusive=True,
        )
        save(root / "status.json", dict(stage="model_complete_archive_pending"))
        backup(config)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run"])
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    config = read(args.config)
    try:
        print(json.dumps(prepare(config) if args.mode == "prepare" else run(config)), flush=True)
    except BaseException as e:
        save(Path(config["output"]) / "status.json", dict(stage="failed", error=repr(e), automatic_retry=False))
        raise
