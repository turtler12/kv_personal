"""Freeze a qualifying development decision without reading confirmation payloads."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from scripts.inkling_paired_quality import summarize
from scripts.inkling_quality import digest, validate_manifest
from scripts.inkling_routing_quality import route_development

DEVELOPMENT_MANIFEST_SHA256 = "d7347dc7949b313d0b775ac2135a3ba1d23763c615ed7d8c3b9d8a4bddc02751"
SEALED_MANIFEST_SHA256 = "45aa40e2a714c7b8705463fff5c1f0e6de47f1b566239cebf4110cb771e64591"
SEALED_MANIFEST_FILE_SHA256 = "ed2d879bef27d0ec2f05c6b8ea413a076f49fb04b38569937b34a62e2d1cd4ac"
SEALED_LEDGER_SHA256 = "11045bd20e363a69a48905630c03a4e31166d22f7b48c2ceee450a828b757e7f"
SEALED_LEDGER_FILE_SHA256 = "6056203a0d4f575d0c633ef23db024fc3a4c038d4a2ec55a70fff4a55dfce16c"
PIN_FIELDS = (
    "training_manifest_sha256",
    "checkpoint_index_sha256",
    "checkpoint_payload_manifest_sha256",
    "checkpoint_readback_receipt_sha256",
    "runtime_archive_sha256",
    "scorer_pins_sha256",
    "generation_config_sha256",
    "tokenizer_sha256",
)


def freeze_decision(manifest, paired, decision, receipt, paired_sha256):
    validate_manifest(manifest)
    if (
        len(manifest["items"]) != 64
        or manifest["provenance"].get("panel_policy", {}).get("label") != "development"
        or manifest["manifest_sha256"] != DEVELOPMENT_MANIFEST_SHA256
    ):
        raise ValueError("require the complete frozen development64 panel")
    if not receipt.get("readback_verified") or receipt.get("files", {}).get("paired.jsonl") != paired_sha256:
        raise ValueError("development paired answers lack matching R2 readback receipt")
    if decision["manifest_sha256"] != manifest["manifest_sha256"]:
        raise ValueError("decision names another development panel")
    if any(not re.fullmatch(r"[0-9a-f]{64}", decision.get(field, "")) for field in PIN_FIELDS):
        raise ValueError("freeze all training, checkpoint, runtime, tokenizer, generation and scorer SHA pins")
    if not re.fullmatch(r"[0-9a-f]{40}", decision.get("runtime_commit", "")):
        raise ValueError("freeze the full runtime commit")
    if not decision.get("candidate_label") or not decision.get("inference_spec"):
        raise ValueError("freeze candidate identity and all transformation/launch settings")
    actual_mappers = {
        row["answers"]["mapped"]["runtime_attempt"]["mapping_receipt"]["translation"]["mapper_sha256"] for row in paired
    }
    if actual_mappers != set(decision.get("mapper_digests", [])) or any(
        not re.fullmatch(r"[0-9a-f]{64}", pin) for pin in actual_mappers
    ):
        raise ValueError("freeze the actual loaded mapper identities, not only the input plans")
    if set(decision["candidate_source_plan_sha256"]) != {
        row["answers"]["mapped"]["source_plan_sha256"] for row in paired
    }:
        raise ValueError("decision names another candidate checkpoint/policy execution")
    if any(
        row["answers"]["mapped"].get("policy_variant", row["answers"]["mapped"]["variant"])
        != decision["candidate_variant"]
        for row in paired
    ):
        raise ValueError("decision names another candidate arm")
    for row in paired:
        candidate = row["answers"]["mapped"]
        if "policy_variant" in candidate:
            pin = decision["inference_spec"].get("dispatch_freeze_sha256", "")
            if not re.fullmatch(r"[0-9a-f]{64}", pin) or candidate.get("policy_dispatch_sha256") != pin:
                raise ValueError("freeze the exact predeclared feature dispatch")
    source = summarize(manifest, [answer for row in paired for answer in row["answers"].values()])
    routing = decision.get("routing_policy")
    if routing is not None:
        if routing["candidate_source_plan_sha256"] != decision["candidate_source_plan_sha256"]:
            raise ValueError("routing and candidate pins differ")
        routed, _ = route_development(manifest, paired, routing)
        if routed["genuine_transfer_quality"]["n"] == 0:
            raise ValueError("all-native fallback is not a translation candidate")
        qualification = routed["hybrid_service_quality"]
    else:
        if any(row["answers"]["mapped"].get("candidate_kind") != "cache_transfer" for row in paired):
            raise ValueError("require genuine translation responses")
        qualification = source
    if not qualification["operational_near_target_point_estimate"]:
        raise ValueError("development quality gate failed: need gap >= -3 pp and full-credit retention >= 95%")
    body = dict(
        format="inkling-confirmation-freeze-v1",
        decision=decision,
        development_paired_sha256=paired_sha256,
        development_source_quality=source,
        development_qualification=qualification,
        acceptance=dict(
            macro_gap_min_pp=-3,
            target_full_credit_retention_min=0.95,
            all_64_officially_scored=True,
            paired_interval_reported_not_used_as_pass_gate=True,
        ),
        sealed_manifest_sha256=SEALED_MANIFEST_SHA256,
        sealed_manifest_file_sha256=SEALED_MANIFEST_FILE_SHA256,
        sealed_ledger_sha256=SEALED_LEDGER_SHA256,
        sealed_ledger_file_sha256=SEALED_LEDGER_FILE_SHA256,
        sealed_payloads_read=False,
        confirmation_queried=False,
        speed_qualified=False,
        once_only=True,
        rule="Freeze and publish this decision before opening confirmation payloads. Run only this candidate/policy. "
        "No tuning or replacement candidate after confirmation outcomes. Report failure or inconclusive results honestly.",
    )
    return dict(body, freeze_sha256=digest(body))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dev-manifest", "paired", "decision", "receipt", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--receipt-sha256", required=True)
    args = p.parse_args()
    receipt_bytes = args.receipt.read_bytes()
    if hashlib.sha256(receipt_bytes).hexdigest() != args.receipt_sha256:
        raise ValueError("development verification receipt SHA mismatch")
    result = freeze_decision(
        json.loads(args.dev_manifest.read_text()),
        [json.loads(line) for line in args.paired.read_text().splitlines()],
        json.loads(args.decision.read_text()),
        json.loads(receipt_bytes),
        hashlib.sha256(args.paired.read_bytes()).hexdigest(),
    )
    result["development_readback_receipt_sha256"] = args.receipt_sha256
    result["freeze_sha256"] = digest({k: v for k, v in result.items() if k != "freeze_sha256"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
