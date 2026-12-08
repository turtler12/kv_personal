"""Offline physical receipt audit for the finite full-KL objective experiment."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from scripts.inkling_dense_hidden_run import save
from scripts.inkling_full_kl_policy import SETTINGS_SHA, qualified
from scripts.inkling_question_residual_run import read, sha


def audit(root):
    root = Path(root)
    registration, verdict = read(root / "registration.json"), read(root / "excluded-verdict.json")
    if registration["settings_sha256"] != SETTINGS_SHA:
        raise ValueError("wrong frozen full-KL settings")
    records = {p.name: read(p) for p in (root / "requests").glob("*.json")}
    if len(records) != 285 or any(r["status"] != "ok" for r in records.values()):
        raise ValueError("need285 completed objective requests plus one native-prefix capture")
    nonces = [r["nonce"] for r in records.values()]
    if len(set(nonces)) != len(nonces):
        raise ValueError("replayed objective request nonce")
    categories = Counter()
    for record in records.values():
        label = record["label"]
        category = (
            "teacher"
            if label == "teacher"
            else "fit"
            if label.startswith("fit")
            else "tune"
            if label.startswith("tune")
            else "excluded"
            if label.startswith("excluded")
            else "parity"
        )
        categories[category] += 1
        ranks = record["projection_ranks"]
        if sorted(r["rank"] for r in ranks) != list(range(8)) or any(r["nonce"] != record["nonce"] for r in ranks):
            raise ValueError("missing native projection rank/nonce")
        expected = list(range(record["spec"]["start"], record["spec"]["stop"]))
        if len(expected) != 64 or any(r["positions"] != expected or not r["native_output_head"] for r in ranks):
            raise ValueError("wrong native causal rows")
        if category != "teacher":
            if sorted(r["rank"] for r in record["loads"]) != list(range(8)) or not all(
                r["prefill_complete"] for r in record["loads"]
            ):
                raise ValueError("missing actual external load")
        else:
            uid_hash = hashlib.sha256(json.dumps(record["uid"], separators=(",", ":")).encode()).hexdigest()
            if sha(root / "teachers" / (uid_hash + ".pt")) != ranks[0]["teacher_sha256"]:
                raise ValueError("full native teacher tensor changed")
    if dict(categories) != dict(teacher=30, fit=216, tune=24, excluded=12, parity=3):
        raise ValueError("frozen per-phase request budget differs")
    if not read(root / "parity.json")["passed"] or read(root / "native-parity-capture.json")["status"] != "ok":
        raise ValueError("native/zero parity proof missing")
    if verdict["passed"] != qualified(verdict["baseline"], verdict["candidate"]):
        raise ValueError("heldout qualification math differs")
    result = dict(
        complete=True,
        native_small_requests=286,
        objective_requests=285,
        categories=dict(categories),
        actual_native_prefill_tokens=sum(r["native_prefill_tokens"] for r in records.values()) + 4095,
        heldout=verdict,
        full_vectors_scored_inside_worker=True,
        trusted_worker_implementation_required=True,
        independent_student_logits_replay=False,
        settings_sha256=SETTINGS_SHA,
        registration_sha256=sha(root / "registration.json"),
        files={str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*.json"))},
        public_promotion_authorized=False,
    )
    save(root / "audit.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    print(json.dumps(audit(parser.parse_args().directory)))
