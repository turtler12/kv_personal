"""CPU-only, outcome-blind alignment supplement to the frozen length audit.

No model class is imported. Original documents are never rewritten, filtered,
or emitted in the receipt. Every case and its deterministic donor are checked.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

# Force this even if a caller supplied a GPU-visible environment.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SOURCE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TARGET_REVISION = "62fe147ff09274aafff903249ac86f3e6c827a85"
BUDGETS = (16384, 32768)
COUNTS = {"train": 64, "dev": 24, "final": 64}
DEPLOYMENT_FILES = {
    "experiment.py", "modeling.py", "tokenization.py", "chat_protocol.py",
    "data.py", "natural_data.py", "run_stage.py",
}
FROZEN_FILES = {
    "manifest.json": "446e45a4a2a1c0f703db6688cfac672fa2b2f52ad2f383b24250381e7ac60279",
    "train.json": "0acf54973cc55308c70a747f858f5c6c4fbec11cc1299a2203a0c61c465d957e",
    "dev.json": "26310708d9aebeed4bdf242e66807b956d2357eacfe8016913308ad86477a320",
    "final.json": "9cf829d7df6e2f5e0830472e453c949bbbd6943571dd341cc77d56295ef017eb",
}
PRIOR_VERIFIER_SHA256 = "e0130eca0518d6c29e74c84b2e842fb24449026a1e9f5c3a3ceb7f6b269da44e"
BASELINE_TOKENIZATION_SHA256 = "b30cf9307a1b8139a11bd46a13200cffd1aa6a2b64d9740b1e91d9ffe8945677"


class AlignmentVerificationError(ValueError):
    """An immutable input or alignment contract failed."""


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def file_hash(path: Path) -> str:
    return digest(path.read_bytes())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AlignmentVerificationError(message)


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, f"cannot load {path.name}")
    module = importlib.util.module_from_spec(spec)
    # dataclasses and similar standard helpers consult sys.modules on import.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def plain_encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def normalization(tokenizer: Any, text: str) -> dict[str, Any]:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    normalizer = getattr(backend, "normalizer", None)
    normalized = normalizer.normalize_str(text) if normalizer is not None else text
    require(isinstance(normalized, str), "backend normalization must return text")
    return {
        "changed": normalized != text,
        "normalized_characters": len(normalized),
        "normalized_sha256": digest(normalized.encode("utf-8")),
    }


def boundary_evidence(offsets: Any, text_length: int, label: str) -> tuple[list, list, dict]:
    """Read consumption certificates independently of the deployed aligner."""
    fields = ("original_spans", "certified_source_ends", "completed_original_ends", "original_length")
    present = [hasattr(offsets, field) for field in fields]
    if not any(present):
        ends = [end for _, end in offsets]
        return ends, ends, {
            "metadata_present": False, "metadata_tokens": 0,
            "eligible_source_boundaries": len(ends), "ineligible_source_boundaries": 0,
            "completed_anchor_count": len(ends), "distinct_completed_anchors": len(set(ends)),
        }
    require(all(present), f"{label} consumption metadata is incomplete")
    require(type(offsets.original_length) is int and offsets.original_length == text_length,
            f"{label} metadata original length mismatch")
    require(tuple(offsets) == tuple(offsets.original_spans), f"{label} metadata spans differ")
    certified = list(offsets.certified_source_ends)
    completed = list(offsets.completed_original_ends)
    require(len(certified) == len(offsets) == len(completed), f"{label} metadata token count mismatch")
    previous_anchor = previous_certificate = 0
    for certificate, anchor in zip(certified, completed):
        require(type(anchor) is int and previous_anchor <= anchor <= text_length,
                f"{label} completed anchor is invalid or not monotone")
        if certificate is not None:
            require(type(certificate) is int and previous_certificate <= certificate == anchor,
                    f"{label} certified end is invalid or differs from completed anchor")
            previous_certificate = certificate
        previous_anchor = anchor
    eligible = sum(end is not None for end in certified)
    return certified, completed, {
        "metadata_present": True, "metadata_tokens": len(offsets),
        "eligible_source_boundaries": eligible,
        "ineligible_source_boundaries": len(offsets) - eligible,
        "completed_anchor_count": len(completed), "distinct_completed_anchors": len(set(completed)),
    }


def verify_selected_boundaries(source_offsets: Any, target_offsets: Any,
                               alignment: list[int], text_length: int) -> dict:
    source_ends, _, source_evidence = boundary_evidence(source_offsets, text_length, "source")
    _, target_ends, target_evidence = boundary_evidence(target_offsets, text_length, "target")
    # The last source index at a duplicate certified boundary is the contract.
    source_by_end = {end: index for index, end in enumerate(source_ends) if end is not None}
    shared = sorted(set(source_by_end).intersection(target_ends))
    fallback_count = fallback_ineligible = 0
    for selected, completed_target in zip(alignment, target_ends):
        preceding = bisect_right(shared, completed_target) - 1
        if preceding < 0:
            require(selected == 0, "pre-shared-boundary fallback must select source index zero")
            fallback_count += 1
            fallback_ineligible += source_ends[0] is None
            continue
        expected_end = shared[preceding]
        require(source_ends[selected] is not None, "selected source boundary is ineligible")
        require(source_ends[selected] <= completed_target,
                "selected source boundary consumes beyond completed target coordinate")
        require(selected == source_by_end[expected_end],
                "selected source index is not the latest eligible shared boundary")
    return {"source": source_evidence, "target": target_evidence,
            "shared_eligible_boundary_count": len(shared),
            "nonfallback_selections_verified": len(alignment) - fallback_count,
            "source_zero_selections": alignment.count(0),
            "source_zero_fallback_selections": fallback_count,
            "fallback_with_ineligible_source_zero": fallback_ineligible,
            "fallback_policy": "source index zero only before the first eligible shared boundary"}


def check_prefix(module: Any, source: Any, target: Any, text: str) -> dict[str, Any]:
    require(isinstance(text, str) and bool(text), "prefix must be non-empty text")
    source_ids, source_offsets = module.encode_with_offsets(source, text)
    target_ids, target_offsets = module.encode_with_offsets(target, text)
    for label, tokenizer, ids, offsets in (
        ("source", source, source_ids, source_offsets),
        ("target", target, target_ids, target_offsets),
    ):
        require(ids == plain_encode(tokenizer, text), f"{label} IDs differ from plain encode")
        require(bool(ids) and len(ids) == len(offsets), f"{label} offset count mismatch")
        previous_start = previous_end = 0
        for start, end in offsets:
            require(0 <= start <= end <= len(text), f"{label} offset outside original text")
            require(start >= previous_start and end >= previous_end,
                    f"{label} offsets are not monotone")
            previous_start, previous_end = start, end
    alignment = module.boundary_alignment(source_offsets, target_offsets)
    require(len(alignment) == len(target_ids), "alignment length differs from target IDs")
    require(all(type(value) is int and 0 <= value < len(source_ids) for value in alignment),
            "alignment outside source range")
    require(all(left <= right for left, right in zip(alignment, alignment[1:])),
            "alignment is not monotone")
    return {
        "original_prefix_sha256": digest(text.encode("utf-8")),
        "original_characters": len(text),
        "original_utf8_bytes": len(text.encode("utf-8")),
        "source_tokens": len(source_ids), "target_tokens": len(target_ids),
        "alignment_length": len(alignment),
        "alignment_min": min(alignment), "alignment_max": max(alignment),
        "alignment_sha256": digest(json.dumps(alignment, separators=(",", ":")).encode()),
        "source_normalization": normalization(source, text),
        "target_normalization": normalization(target, text),
        "boundary_proof": verify_selected_boundaries(source_offsets, target_offsets, alignment, len(text)),
    }


def validate_bindings(*, bundle: Path, source_dir: Path, deployment_manifest: Path,
                      deployment_manifest_sha256: str, prior_audit: Path,
                      prior_audit_sha256: str, source_path: Path, target_path: Path,
                      frozen_files: dict[str, str] = FROZEN_FILES) -> tuple[dict, dict]:
    require(file_hash(deployment_manifest) == deployment_manifest_sha256,
            "deployment manifest hash mismatch")
    deployment = json.loads(deployment_manifest.read_bytes())
    require(deployment.get("version") == "src-v006", "requires immutable src-v006 deployment")
    require(set(deployment.get("files", {})) == DEPLOYMENT_FILES,
            "deployment must bind all seven source files")
    for name, expected in deployment["files"].items():
        require(file_hash(source_dir / name) == expected, f"deployment source hash mismatch: {name}")
    require(deployment["files"]["tokenization.py"] != BASELINE_TOKENIZATION_SHA256,
            "corrected tokenization has not replaced the src-v004 implementation")
    require(file_hash(prior_audit) == prior_audit_sha256, "prior audit hash mismatch")
    prior = json.loads(prior_audit.read_bytes())
    require(prior.get("passed") is True and prior.get("outcomes_loaded_or_seen") is False,
            "prior length/framing audit must have passed without outcomes")
    require(prior.get("verifier_source_sha256", {}).get("verify_natural_bundle.py")
            == PRIOR_VERIFIER_SHA256, "prior length verifier identity mismatch")
    require(prior.get("frozen_file_sha256") == frozen_files, "prior frozen file identities differ")
    for name, expected in frozen_files.items():
        require(file_hash(bundle / name) == expected, f"frozen bundle hash mismatch: {name}")
    for label, snapshot, revision in (("source", source_path, SOURCE_REVISION),
                                      ("target", target_path, TARGET_REVISION)):
        require(snapshot.name == revision and prior.get(label, {}).get("revision") == revision,
                f"{label} model revision mismatch")
        identity = prior[label].get("identity_file_sha256", {})
        require("config.json" in identity and len(identity) > 1,
                f"{label} prior audit lacks tokenizer asset hashes")
        for name, expected in identity.items():
            relative = Path(name)
            require(not relative.is_absolute() and ".." not in relative.parts,
                    "invalid tokenizer asset relative path")
            require(file_hash(snapshot / relative) == expected, f"{label} tokenizer asset drift: {name}")
    return deployment, prior


def verify_cases(*, bundle: Path, prior: dict, module: Any, natural: Any,
                 source: Any, target: Any, protocol: Any,
                 expected_counts: dict[str, int] = COUNTS) -> dict[str, Any]:
    prior_rows = {row["id"]: row for row in prior["cases"]}
    require(len(prior_rows) == len(prior["cases"]), "prior audit contains duplicate case IDs")
    rows = []
    for split, count in expected_counts.items():
        cases = json.loads((bundle / f"{split}.json").read_bytes())
        require(len(cases) == count * len(BUDGETS), f"wrong frozen case count: {split}")
        for budget in BUDGETS:
            pool = [case for case in cases if case["budget"] == budget]
            require(len(pool) == count, f"wrong frozen case count: {split}/{budget}")
            for index, case in enumerate(pool):
                require(case["split"] == split, "case split differs from containing file")
                require(case["id"] in prior_rows, f"case missing from prior audit: {case['id']}")
                old = prior_rows[case["id"]]
                require(old["split"] == split and old["budget"] == budget,
                        "prior audit case split/budget drift")
                suffix = protocol.suffix(plain_encode(target, "\n\n" + case["suffix"]))
                limit = budget - len(protocol.front) - len(suffix) - 64
                paired = natural.select_natural_wrong_source_case(
                    case, pool[index + 1:] + pool[:index + 1], max_target_prefix_tokens=limit)
                donor_id = paired["wrong_source"]["id"]
                require(donor_id == old["wrong_source_id"], "deterministic donor changed from prior audit")
                checked = {}
                for arm, text in (("original", case["prefix"]), ("wrong_source", paired["wrong_prefix"])):
                    try:
                        checked[arm] = check_prefix(module, source, target, text)
                    except Exception as exc:
                        raise AlignmentVerificationError(
                            f"{case['id']} {arm} prefix alignment failed: {exc}"
                        ) from exc
                original, donor = checked["original"], checked["wrong_source"]
                require(original["source_tokens"] == old["source_plain_prefix_tokens"]
                        and original["target_tokens"] == old["target_plain_prefix_tokens"],
                        "plain prefix token counts drifted from prior audit")
                require(donor_id in prior_rows, "donor missing from prior audit")
                donor_old = prior_rows[donor_id]
                require(donor["source_tokens"] == donor_old["source_plain_prefix_tokens"]
                        and donor["target_tokens"] == donor_old["target_plain_prefix_tokens"],
                        "donor token counts drifted from prior audit")
                rows.append({"id": case["id"], "split": split, "budget": budget,
                             "document_sha256": case["document_sha256"], "original": original,
                             "wrong_source_id": donor_id, "wrong_source": donor})
    require({row["id"] for row in rows} == set(prior_rows) and len(rows) == len(prior_rows),
            "supplemental case set differs from prior audit")
    changes = [{"id": row["id"], "arm": arm, "tokenizer": label,
                "prefix_id": row["id"] if arm == "original" else row["wrong_source_id"]}
               for row in rows for arm in ("original", "wrong_source")
               for label in ("source", "target") if row[arm][f"{label}_normalization"]["changed"]]
    proofs = [row[arm]["boundary_proof"] for row in rows for arm in ("original", "wrong_source")]
    boundary_summary = {
        "prefixes_with_source_metadata": sum(proof["source"]["metadata_present"] for proof in proofs),
        "prefixes_with_target_metadata": sum(proof["target"]["metadata_present"] for proof in proofs),
        "source_metadata_tokens": sum(proof["source"]["metadata_tokens"] for proof in proofs),
        "target_metadata_tokens": sum(proof["target"]["metadata_tokens"] for proof in proofs),
        "source_eligible_boundaries": sum(proof["source"]["eligible_source_boundaries"] for proof in proofs),
        "source_ineligible_boundaries": sum(proof["source"]["ineligible_source_boundaries"] for proof in proofs),
    }
    for name in ("source_zero_selections", "source_zero_fallback_selections",
                 "fallback_with_ineligible_source_zero", "nonfallback_selections_verified"):
        boundary_summary[name] = sum(proof[name] for proof in proofs)
    return {"case_count": len(rows), "prefix_checks": 2 * len(rows),
            "tokenizer_offset_checks": 4 * len(rows), "normalization_changed_checks": len(changes),
            "normalization_changed_identities": changes,
            "case_counts_per_budget": dict(expected_counts), "boundary_proof_summary": boundary_summary,
            "cases": rows}


def synthetic_regression(*, module: Any, baseline_path: Path, source_dir: Path,
                         source: Any, target: Any) -> dict[str, Any]:
    require(file_hash(baseline_path) == BASELINE_TOKENIZATION_SHA256,
            "preserved src-v004 tokenization hash mismatch")
    baseline = load_module(baseline_path, "alignment_baseline_v004")
    data = load_module(source_dir / "data.py", "alignment_synthetic_data")
    rows = []
    for budget in (2048, 16384, 32768):
        for index in range(12):
            case = data.generate_case("dev", index, budget, target,
                                      task=("lookup", "composition", "prose")[index % 3],
                                      seed=20261016, reserve=160)
            for field in ("prefix", "wrong_prefix"):
                text = case[field]
                require(text.isascii(), "synthetic regression prefix is not ASCII")
                checked = check_prefix(module, source, target, text)
                old_offsets = []
                for tokenizer in (source, target):
                    before = baseline.encode_with_offsets(tokenizer, text)
                    after = module.encode_with_offsets(tokenizer, text)
                    require(before == after, "synthetic IDs/offsets differ from src-v004")
                    old_offsets.append(before[1])
                require(baseline.boundary_alignment(*old_offsets) == module.boundary_alignment(*old_offsets),
                        "synthetic alignment differs from src-v004")
                rows.append({"id": case["id"], "budget": budget, "field": field,
                             "prefix_sha256": checked["original_prefix_sha256"]})
    return {"passed": True, "cases": 36, "prefix_checks": len(rows), "seed": 20261016,
            "split": "dev", "baseline_tokenization_sha256": BASELINE_TOKENIZATION_SHA256,
            "rows": rows}


def write_receipt(path: Path, receipt: dict) -> None:
    # Exclusive creation preserves every prior attempt, including failures.
    with path.open("x") as stream:
        json.dump(receipt, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "source-dir", "deployment-manifest", "prior-audit", "source", "target", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--deployment-manifest-sha256", required=True)
    parser.add_argument("--prior-audit-sha256", required=True)
    parser.add_argument("--baseline-tokenization", type=Path)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    for protected in (args.bundle.resolve(), args.source_dir.resolve(), args.source.resolve(), args.target.resolve()):
        if output == protected or protected in output.parents:
            parser.error("output must be outside frozen data, deployed sources and model snapshots")
    if output.exists():
        parser.error("output already exists; preserve it and choose a new attempt path")
    receipt = {"passed": False, "verified_at": time.time(), "outcomes_loaded_or_seen": False,
               "model_weights_loaded": False, "gpu_work_performed": False,
               "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
               "verifier_source_sha256": file_hash(Path(__file__)),
               "deployment_manifest_sha256": args.deployment_manifest_sha256,
               "prior_length_audit_sha256": args.prior_audit_sha256}
    try:
        deployment, prior = validate_bindings(
            bundle=args.bundle, source_dir=args.source_dir,
            deployment_manifest=args.deployment_manifest,
            deployment_manifest_sha256=args.deployment_manifest_sha256,
            prior_audit=args.prior_audit, prior_audit_sha256=args.prior_audit_sha256,
            source_path=args.source, target_path=args.target)
        module = load_module(args.source_dir / "tokenization.py", "alignment_tokenization_v006")
        natural = load_module(args.source_dir / "natural_data.py", "alignment_natural_v006")
        chat = load_module(args.source_dir / "chat_protocol.py", "alignment_chat_v006")
        from transformers import AutoTokenizer, MistralCommonBackend

        source = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
        target = MistralCommonBackend.from_pretrained(args.target, local_files_only=True)
        receipt.update(verify_cases(bundle=args.bundle, prior=prior, module=module, natural=natural,
                                    source=source, target=target, protocol=chat.ChatProtocol.build(target)))
        receipt.update({"source_version": "src-v006", "deployment_source_sha256": deployment["files"],
                        "frozen_file_sha256": FROZEN_FILES,
                        "source_revision": SOURCE_REVISION, "target_revision": TARGET_REVISION,
                        "source_tokenizer_class": type(source).__name__,
                        "target_tokenizer_class": type(target).__name__})
        if args.baseline_tokenization:
            receipt["synthetic_regression"] = synthetic_regression(
                module=module, baseline_path=args.baseline_tokenization, source_dir=args.source_dir,
                source=source, target=target)
        receipt["passed"] = True
    except BaseException as exc:
        receipt.update({"error": str(exc), "traceback": traceback.format_exc()})
        write_receipt(output, receipt)
        raise
    write_receipt(output, receipt)
    print(json.dumps({"passed": True, "cases": receipt["case_count"], "output": str(output)}))


if __name__ == "__main__":
    main()
