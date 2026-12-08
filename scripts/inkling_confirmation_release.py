"""CPU-only confirmation gate: verify quality and matched timing before sealed IO."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import tarfile
from pathlib import Path

from scripts.inkling_confirmation_gate import DEVELOPMENT_MANIFEST_SHA256
from scripts.inkling_paired_quality import summarize
from scripts.inkling_quality import digest, validate_manifest

MINI_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
SMALL_REVISION = "885d78bfca61a7e9a498e33cfa7ad35850533b8c"
CHECKPOINT_SHA256 = "485065f8099b4abf9582553f2a25f38e1f4af20c69e90f548d2d57f596ff4b80"
DISPATCH_SHA256 = "410a29e256671d7e7dbf403c6bf44460d2d6c7f7c2732ba69d74e9b963a1cbeb"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_quality(manifest, paired, *, expected_manifest=DEVELOPMENT_MANIFEST_SHA256, require_qualified=True):
    validate_manifest(manifest)
    if (
        manifest["manifest_sha256"] != expected_manifest
        or manifest["provenance"].get("panel_policy", {}).get("label") != "development"
    ):
        raise ValueError("need the frozen development panel")
    quality = summarize(manifest, [a for row in paired for a in row["answers"].values()])
    policies, mappers, transfers = [], set(), 0
    for row in paired:
        candidate, native = row["answers"]["mapped"], row["answers"]["big"]
        if (
            candidate.get("policy_variant") != "bounded_hybrid_native_short"
            or candidate.get("policy_dispatch_sha256") != DISPATCH_SHA256
            or candidate["generation"] != native["generation"]
        ):
            raise ValueError("candidate is not the frozen bounded length-only service")
        work = candidate["policy_work"]
        long = work["original_context_tokens"] >= 1024
        if work["mini_full_routing_input_tokens"] != 0:
            raise ValueError("bounded service cannot use original-full Mini routing")
        if not long:
            if (
                candidate.get("candidate_kind") != "native_full_prompt_fallback"
                or work["mini_selected_capture_input_tokens"] != 0
                or any(candidate[k] != native[k] for k in ("answer_raw", "raw_response", "score"))
            ):
                raise ValueError("short fallback must be the actual unchanged native Small answer")
            continue
        transfers += 1
        attempt = candidate["runtime_attempt"]
        trans = attempt["mapping_receipt"]["translation"]
        selective = trans["selective"]
        policy = selective["policy"]
        if (
            candidate.get("candidate_kind") != "cache_transfer"
            or policy["full_donor_used"]
            or policy["source_attention_used"]
            or len(attempt["load_receipts"]) != 8
            or sorted(r["rank"] for r in attempt["load_receipts"]) != list(range(8))
            or not all(r["prefill_complete"] for r in attempt["load_receipts"])
        ):
            raise ValueError("missing genuine bounded transfer worker proofs")
        if (
            not 0 < trans["source_total_forward_tokens"] == len(selective["donor_input_ids"]) <= 2048
            or trans["source_input_ids_sha256"] != digest(selective["donor_input_ids"])
            or trans["source_full_original_context_forwarded"]
            or trans["source_future_lookahead"]
        ):
            raise ValueError("wrong actual donor work")
        if (
            trans["source_identity"]["model_revision"] != MINI_REVISION
            or trans["target_identity"]["model_revision"] != SMALL_REVISION
        ):
            raise ValueError("development model revisions differ")
        policies.append(policy)
        mappers.add(trans["mapper_sha256"])
    if not transfers or len(mappers) != 1 or any(p != policies[0] for p in policies):
        raise ValueError("inconsistent or absent genuine transfer branch")
    if require_qualified and not quality["operational_near_target_point_estimate"]:
        raise ValueError("development quality fails gap>=-3pp and retention>=95%")
    return dict(
        quality=quality, donor_policy=policies[0], mapper_sha256=next(iter(mappers)), genuine_transfer_n=transfers
    )


def timing_members(directory):
    directory = Path(directory)
    receipt = json.loads((directory / "verified.json").read_text())
    complete = json.loads((directory / "complete.json").read_text())
    archive = directory / "evidence.tar"
    if (
        not receipt["full_archive_and_member_readback_verified"]
        or sha(directory / "complete.json") != receipt["manifest_sha256"]
        or sha(archive) != receipt["archive_sha256"]
        or sha(archive) != complete["archive_sha256"]
    ):
        raise ValueError("timing lacks matching immutable R2 readback proof")
    result = {}
    with tarfile.open(archive) as stream:
        entries = stream.getmembers()
        if len(entries) != len(complete["files"]) or {e.name for e in entries} != set(complete["files"]):
            raise ValueError("timing archive membership mismatch")
        for entry in entries:
            if not entry.isfile() or Path(entry.name).is_absolute() or ".." in Path(entry.name).parts:
                raise ValueError("unsafe timing archive member")
            data = stream.extractfile(entry).read()
            pin = complete["files"][entry.name]
            if len(data) != pin["bytes"] or hashlib.sha256(data).hexdigest() != pin["sha256"]:
                raise ValueError("timing archive member hash mismatch")
            if entry.name.endswith(".json"):
                result[entry.name] = json.loads(data)
    return result, complete, receipt


def verify_deployment(deployment, quality, *, mini_world=1):
    policy = quality["donor_policy"]
    if (
        deployment["policy"] != policy
        or deployment["checkpoint_sha256"] != CHECKPOINT_SHA256
        or deployment["batch_size"] != 1
    ):
        raise ValueError("timing measured another policy/checkpoint or concurrency")
    mini, small = deployment["mini"], deployment["small"]
    if (
        mini["identity"]["model_revision"] != MINI_REVISION
        or small["identity"]["model_revision"] != SMALL_REVISION
        or small["identity"]["world"] != 8
        or mini["identity"]["world"] != mini_world
    ):
        raise ValueError("timing model deployment differs")
    if (
        mini["implementation_sha256"] != small["implementation_sha256"]
        or deployment["implementation_sha256"] != small["implementation_sha256"]
    ):
        raise ValueError("timing services use different implementations")
    return digest([mini, small, CHECKPOINT_SHA256, policy])


def verify_transfer_pair(native, mapped, deployment, quality, *, context_tokens, mini_world=1):
    identity = verify_deployment(deployment, quality, mini_world=mini_world)
    policy = quality["donor_policy"]
    small = deployment["small"]
    for row in (native, mapped):
        if (
            row["status"] != "ok"
            or row["deployment_sha256"] != identity
            or row["policy"] != policy
            or not isinstance(row["client_ttft_ms"], (int, float))
            or not math.isfinite(row["client_ttft_ms"])
            or row["client_ttft_ms"] <= 0
            or row["terminal"]["token_ids"] != row["token_ids"]
        ):
            raise ValueError("failed/unmatched actual timing request")
    if (
        native["original_input_ids_sha256"] != mapped["original_input_ids_sha256"]
        or native["prompt_tokens"] != mapped["prompt_tokens"]
        or native["prompt_tokens"] != context_tokens
        or native["terminal"]["injected_tokens"] != 0
        or native["terminal"]["native_prompt_tokens"] != native["prompt_tokens"]
    ):
        raise ValueError("native timing is not the same full original prompt")
    selective, capture = mapped["selective"], mapped["capture"]
    donor = selective["donor_input_ids"]
    target = mapped["actual_target_input_ids"]
    if (
        selective["policy"] != policy
        or selective["original_input_ids_sha256"] != native["original_input_ids_sha256"]
        or not 0 < len(donor) <= 2048
        or capture["source_prompt_tokens"] != len(donor)
        or capture["original_full_prompt_forwarded"]
        or mapped["translation"]["mapper_sha256"] != quality["mapper_sha256"]
        or mapped["translation"]["source_total_forward_tokens"] != len(donor)
        or mapped["compact_input_ids_sha256"] != digest(target)
        or mapped["native_head_amortized"]
    ):
        raise ValueError("timing omits source/head work or changes mapping")
    proofs = capture["actual_qkv_proofs"]
    if sorted(p["rank"] for p in proofs) != list(range(mini_world)):
        raise ValueError("missing actual donor rank proof")
    for proof in proofs:
        if (
            proof["length"] != len(donor)
            or proof["input_ids_sha256"] != digest(donor)
            or proof["selection_used_attention"]
            or not proof["visits"]
        ):
            raise ValueError("source proof is not the bounded donor")
        for visit in proof["visits"]:
            ranges = proof["ranges"][str(visit)]
            if (
                ranges[0][0] != 0
                or ranges[-1][1] != len(donor)
                or any(a[1] != b[0] for a, b in zip(ranges[:-1], ranges[1:], strict=True))
            ):
                raise ValueError("source prefill has gaps/replayed positions")
            samples = proof["samples"][str(visit)]
            if [s["position"] for s in samples] != proof["sample_positions"] or any(
                set(s) != {"position", "q", "k", "v"} for s in samples
            ):
                raise ValueError("incomplete actual source QKV samples")
    loaded = mapped["terminal"]["load_receipts"]
    if sorted(r["rank"] for r in loaded) != list(range(8)):
        raise ValueError("missing receiver rank proof")
    for row in loaded:
        expected = len(target) - 44
        if (
            row["identity"] != small["identity"]
            or row["prefix_length"] != 44
            or row["prefix_sha256"] != digest(target[:44])
            or row["prompt_length"] != len(target)
            or not row["prefill_complete"]
            or any(
                row[k] != expected
                for k in ("native_tokens_expected", "native_tokens_scheduled", "native_tokens_observed")
            )
        ):
            raise ValueError("receiver suffix was not fully and correctly computed")
        position = 44
        for i, chunk in enumerate(row["native_prefill_chunks"]):
            if (
                chunk["start"] != position
                or chunk["stop"] <= position
                or not (chunk["scheduled"] == chunk["observed"] == chunk["stop"] - position)
                or chunk["scheduled"] != chunk["stop"] - position
                or chunk["restored_prefix"] != (i == 0)
            ):
                raise ValueError("receiver suffix gap/duplicate work")
            position = chunk["stop"]
        if position != len(target):
            raise ValueError("receiver suffix incomplete")
    return native["client_ttft_ms"] / mapped["client_ttft_ms"]


def verify_timing(deployment, summary, attempts, quality):
    verify_deployment(deployment, quality)
    indexed = {(r["uid"], r["arm"]): r for r in attempts}
    uids = {r["uid"] for r in attempts}
    if (
        len(indexed) != len(attempts)
        or len(attempts) != 6
        or len(uids) != 3
        or set(indexed) != {(uid, arm) for uid in uids for arm in ("native-small", "selective-transfer")}
    ):
        raise ValueError("require exactly three unique native/transfer timing pairs")
    ratios = []
    for uid in uids:
        native, mapped = indexed[uid, "native-small"], indexed[uid, "selective-transfer"]
        ratios.append(
            verify_transfer_pair(native, mapped, deployment, quality, context_tokens=summary["context_tokens"])
        )
    medians = {
        arm: statistics.median(r["client_ttft_ms"] for r in attempts if r["arm"] == arm)
        for arm in ("native-small", "selective-transfer")
    }
    for arm, value in medians.items():
        observed = summary["arms"][arm]
        if (
            observed["attempts"] != 3
            or observed["successful"] != 3
            or not math.isclose(observed["median_client_ttft_ms"], value, rel_tol=1e-9)
        ):
            raise ValueError("timing summary differs from actual six requests")
    speed = medians["native-small"] / medians["selective-transfer"]
    if speed <= 1 or statistics.median(ratios) <= 1:
        raise ValueError("same-policy end-to-end timing has no measured benefit")
    return dict(
        context_tokens=summary["context_tokens"],
        pairs=3,
        median_client_ttft_ms=medians,
        median_speedup=speed,
        paired_speedups=sorted(ratios),
        same_policy=True,
        benefit_measured=True,
        startup_excluded=True,
        inference_not_population_guarantee=True,
    )
