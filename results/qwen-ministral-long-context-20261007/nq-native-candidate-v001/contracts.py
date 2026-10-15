"""Externally supplied immutable DEV inputs; this module never selects a cohort."""

import hashlib
import json
from pathlib import Path

VERSION = "nq-native-candidate-v001"
BUDGETS = (16384, 32768)
CASES_PER_BUDGET = 24
RESERVE = 256
SEED = 20261016
SCORING_PROTOCOL_SHA = (
    "4df7c046d8a1f08e00a9452eba397629751a63f32dc65a757cea206f3177df41"
)
PROMPT_SHA = "679012dc5edd7b9fd69840c2beeed8e07ad6ff929713f9f5bb8fd8d195660688"
SCORING_FILES = {
    "projection.py": "63b7bcc69961570c1ecccbc85cc1dbe57d622ed5049d610455980eaf25b60d0a",
    "fixed_decision.py": "b916dfca3fac5ce4812c7cd903c64e55534fda235d0d9dd6df49d1e943ea4519",
    "protocol.json": SCORING_PROTOCOL_SHA,
    "prompt.txt": PROMPT_SHA,
}
SOURCE_FILES = {
    "modeling.py": "2ed695dd932ba244f2c7253c54b40c6598cc3f38fd4c722edec64f1024862905",
    "tokenization.py": "ac145c0598b6a6b8323001cd411df996e7fb74f89338399a32fc5335351f4412",
    "chat_protocol.py": "5f71ecbf59d7b09620e7f8fa558331d4952ab37a4ab049395e675994647c03f7",
}


class AdmissionError(ValueError):
    pass


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha(value):
    return hashlib.sha256(value).hexdigest()


def digest(value):
    return sha(canonical(value).encode())


def regular(path, expected):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or sha(path.read_bytes()) != expected:
        raise AdmissionError("immutable file missing or hash mismatch: " + str(path))
    return path


def bound_file(root, item):
    relative = Path(item["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise AdmissionError("manifest paths must stay in its bundle")
    path = Path(root) / relative
    if any(p.is_symlink() for p in [path, *path.parents] if p != Path(root).parent):
        raise AdmissionError("symlink manifest path")
    return regular(path, item["sha256"])


def canonical_annotations(raw):
    if type(raw) is not list or not raw:
        raise AdmissionError("all original per-annotation HF values are required")
    result = []
    for annotation in raw:
        if type(annotation) is not dict:
            raise AdmissionError("invalid raw original annotation")
        expanded = dict(annotation)
        spans = annotation.get("short_answers")
        if type(spans) is dict:
            if (
                any(type(v) is not list for v in spans.values())
                or len({len(v) for v in spans.values()}) != 1
            ):
                raise AdmissionError("original short-answer column lengths differ")
            expanded["short_answers"] = [
                dict(zip(spans, values, strict=True))
                for values in zip(*spans.values(), strict=True)
            ]
        elif type(spans) is list:
            expanded["short_answers"] = [dict(span) for span in spans]
        else:
            raise AdmissionError("invalid original short-answer representation")
        result.append(expanded)
    return result


def validate_case(case, entry):
    for key in ("id", "example_id", "budget", "cluster_id"):
        if case.get(key) != entry.get(key):
            raise AdmissionError("case/manifest identity mismatch: " + key)
    if case.get("split") != "dev" or case["budget"] not in BUDGETS:
        raise AdmissionError("only immutable DEV cases at 16K/32K are permitted")
    for key in ("prefix", "question"):
        if type(case.get(key)) is not str or not case[key]:
            raise AdmissionError("case needs exact nonempty prefix and question")
    if not case.get("raw_annotation_representation"):
        raise AdmissionError("raw annotation representation must be disclosed")
    if (
        canonical_annotations(case["raw_original_annotations"])
        != case["all_original_annotations"]
    ):
        raise AdmissionError(
            "canonical gold omits or changes original annotation/span data"
        )
    if (
        digest(case["raw_original_annotations"])
        != case["raw_original_annotations_sha256"]
    ):
        raise AdmissionError("raw original annotation-array hash differs")
    bindings = {
        "prefix_sha256": sha(case["prefix"].encode()),
        "sidecar_sha256": digest(case["retained_token_to_character"]),
        "original_annotations_sha256": digest(case["all_original_annotations"]),
    }
    if any(case.get(k) != v for k, v in bindings.items()):
        raise AdmissionError(
            "case prefix/sidecar/all-original-annotation binding differs"
        )
    if (
        type(case["all_original_annotations"]) is not list
        or len(case["all_original_annotations"]) < 2
    ):
        raise AdmissionError("complete original annotation array is required")
    if (
        not case.get("original_document_sha256")
        or not case.get("original_row_sha256")
        or not case.get("raw_original_annotations_sha256")
    ):
        raise AdmissionError("original full-document/record provenance is required")
    lengths = case["audited_lengths"]
    target, source = (
        lengths["target_total_with_reserve"],
        lengths["source_total_with_reserve"],
    )
    if (
        type(target) is not int
        or type(source) is not int
        or not 0 < source <= 40960
        or not case["budget"] * 0.9 <= target <= case["budget"]
    ):
        raise AdmissionError("case violates unchanged length band/source cap")


def validate_prefix_audit(case, prompt):
    prefix = case["audited_prefix_metadata"]
    query_sha = sha(prompt.replace("{question}", case["question"]).encode())
    if not (
        case["audited_query_sha256"] == query_sha == prefix["query_sha256"]
        and prefix["budget"] == case["budget"]
        and prefix["cutoff_char"] == len(case["prefix"])
        and prefix["prefix_sha256"] == case["prefix_sha256"]
        and prefix["cutoff_uses_gold"] is False
        and prefix["length_eligible"] is True
        and prefix["length_exclusions"] == prefix["shared_exclusions"] == []
        and prefix["cohort_eligible"]["strict_support"] is True
        and prefix["retention"]["cohorts"]["strict_support"] is True
        and prefix["retained_visible_tokens"]
        == sum(v is not None for v in case["retained_token_to_character"])
        and prefix["original_visible_tokens"] >= prefix["retained_visible_tokens"]
        and prefix["original_visible_characters"] >= prefix["cutoff_char"]
    ):
        raise AdmissionError("retained prefix/query/strict-support audit mismatch")
    for name in ("source", "target"):
        lengths = prefix["lengths"][name]
        if not (
            lengths["total_with_reserve"]
            == case["audited_lengths"][name + "_total_with_reserve"]
            and lengths["framed_input_tokens"] + RESERVE
            == lengths["total_with_reserve"]
            and type(lengths["document_tokens"]) is int
            and lengths["document_tokens"] > 0
            and type(lengths["query_tokens"]) is int
            and lengths["query_tokens"] > 0
        ):
            raise AdmissionError("prefix audit component lengths mismatch")
    if case["original_annotation_count"] != len(
        case["raw_original_annotations"]
    ) or case["raw_annotation_sha256"] != [
        digest(a) for a in case["raw_original_annotations"]
    ]:
        raise AdmissionError("original annotation count/per-annotation hashes mismatch")


def validate_grouping(manifest, files):
    result, protocol, inventory = (
        files[k] for k in ("grouping_result", "grouping_protocol", "input_inventory")
    )
    database_sha = manifest["source_database_sha256"]
    bindings = dict(
        grouping_result_sha256=manifest["grouping_result"]["sha256"],
        grouping_protocol_sha256=manifest["grouping_protocol"]["sha256"],
        input_database_sha256=database_sha,
        input_bindings_sha256=manifest["input_inventory"]["sha256"],
    )
    for name in ("grouping_review", "cohort_review"):
        review = files[name]
        if review.get("approved_for_native_dev") is not True or any(
            review.get(k) != v for k, v in bindings.items()
        ):
            raise AdmissionError(
                "positive review is not bound to exact grouping inputs: " + name
            )
    if not (
        result["status"] == "complete"
        and result["protocol_sha256"] == bindings["grouping_protocol_sha256"]
        and result["bindings_sha256"]
        == protocol["input_bindings_sha256"]
        == bindings["input_bindings_sha256"]
        and protocol["input_database_sha256"]
        == inventory["database"]["sha256"]
        == database_sha
        and result["input_fingerprint"]["files"][inventory["database"]["path"]][
            "sha256"
        ]
        == database_sha
    ):
        raise AdmissionError("grouping result/protocol/inventory provenance mismatch")
    for item in inventory["sidecars"]:
        if (
            result["input_fingerprint"]["files"][item["path"]]["sha256"]
            != item["sha256"]
        ):
            raise AdmissionError("grouping sidecar provenance mismatch")
    allocation = result["strict_support"]["allocation"]
    if allocation["feasible_under_observed_grouping"] is not True:
        raise AdmissionError("strict-support allocation is not feasible")
    clusters = {c["cluster_id"]: c for c in result["clusters"]}
    if len(clusters) != len(result["clusters"]):
        raise AdmissionError("duplicate grouping clusters")
    dev = {c["cluster_id"] for c in result["clusters"] if c["pilot_reserved"]} | set(
        allocation["additional_development_clusters"]
    )
    final = set()
    for budget in BUDGETS:
        d, f = (
            allocation["development_panels"][str(budget)],
            allocation["untouched_final_panels"][str(budget)],
        )
        if (
            len(d) != len(set(d))
            or len(d) != 24
            or len(f) != len(set(f))
            or len(f) != 64
        ):
            raise AdmissionError("grouping witness panel size mismatch")
        dev.update(d)
        final.update(f)
        selected = [c for c in manifest["cases"] if c["budget"] == budget]
        if {c["cluster_id"] for c in selected} != set(d):
            raise AdmissionError("DEV cases differ from reviewed allocation witness")
        for cluster_id in d + f:
            cluster = clusters[cluster_id]
            if (
                cluster["quarantine_reasons"]
                or not cluster["eligible_case_ids_by_budget"][str(budget)]
            ):
                raise AdmissionError("quarantined or ineligible selected cluster")
        for case in selected:
            cluster = clusters[case["cluster_id"]]
            if (
                case["example_id"]
                != min(cluster["eligible_case_ids_by_budget"][str(budget)])
                or case["example_id"] not in cluster["example_ids"]
            ):
                raise AdmissionError(
                    "case is not fixed lexicographic cluster representative"
                )
    group = files["grouping_review"]
    if (
        dev & final
        or set(group["dev_cluster_ids"]) != dev
        or set(group["final_cluster_ids"]) != final
    ):
        raise AdmissionError(
            "complete DEV reservation/final witness mismatch or overlap"
        )
    partition, reservations = files["partition_metadata"], files["final_reservations"]
    expected_components = [
        dict(
            c,
            partition="dev-reserved"
            if c["cluster_id"] in dev
            else "final-reserved"
            if c["cluster_id"] in final
            else "unused",
        )
        for c in result["clusters"]
    ]
    if not (
        partition.get("schema") == "nq-native-partition-metadata-v001"
        and partition.get("dev_cluster_ids") == sorted(dev)
        and partition.get("final_cluster_ids") == sorted(final)
        and partition.get("development_panels") == allocation["development_panels"]
        and partition.get("final_panels") == allocation["untouched_final_panels"]
        and partition.get("development_final_overlap")
        == partition.get("pilot_final_overlap")
        == 0
        and partition.get("components") == expected_components
        and partition.get("model_outcomes_seen") is False
        and reservations.get("schema") == "nq-final-reservation-metadata-only-v001"
        and reservations.get("model_cases_emitted") is False
        and reservations.get("final_cluster_ids") == sorted(final)
        and reservations.get("panels") == allocation["untouched_final_panels"]
        and reservations.get("members")
        == {c: clusters[c]["example_ids"] for c in sorted(final)}
    ):
        raise AdmissionError(
            "copied DEV/final partition metadata differs from grouping proof"
        )


def load_manifest(path, expected_sha):
    path = regular(path, expected_sha)
    root = path.parent
    manifest = json.loads(path.read_text())
    if (
        manifest.get("schema") != "nq-native-dev-manifest-v001"
        or manifest.get("split") != "dev"
    ):
        raise AdmissionError(
            "externally reviewed DEV manifest required; final is forbidden"
        )
    if (
        manifest.get("scoring_protocol_sha256") != SCORING_PROTOCOL_SHA
        or manifest.get("prompt_sha256") != PROMPT_SHA
    ):
        raise AdmissionError("frozen scoring protocol/prompt mismatch")
    if manifest.get("cohort") != "strict_support":
        raise AdmissionError("explicit externally reviewed cohort required")
    reviews = {}
    for name in (
        "cohort_review",
        "grouping_review",
        "audit_policy",
        "grouping_result",
        "grouping_protocol",
        "input_inventory",
        "partition_metadata",
        "final_reservations",
    ):
        p = bound_file(root, manifest[name])
        reviews[name] = json.loads(p.read_text())
    if (
        reviews["cohort_review"].get("approved_for_native_dev") is not True
        or reviews["cohort_review"].get("cohort") != manifest["cohort"]
    ):
        raise AdmissionError("cohort has not been approved for native DEV")
    if (
        reviews["grouping_review"].get("dev_final_disjoint") is not True
        or reviews["grouping_review"].get("near_duplicate_review_complete") is not True
    ):
        raise AdmissionError("whole-article/near-duplicate DEV/final review is missing")
    prompt = bound_file(root, manifest["prompt"]).read_text()
    if sha(prompt.encode()) != PROMPT_SHA:
        raise AdmissionError("frozen prompt file mismatch")
    validate_grouping(manifest, reviews)
    policy = reviews["audit_policy"]
    if (
        policy.get("reserve") != 256
        or policy.get("source_limit") != 40960
        or policy.get("total_band_inclusive") != [0.9, 1.0]
        or policy.get("fixed_provisional_prompt_sha256") != PROMPT_SHA
    ):
        raise AdmissionError("audited length/prompt policy mismatch")
    entries = manifest["cases"]
    cases = []
    for entry in entries:
        case = json.loads(bound_file(root, entry).read_text())
        validate_case(case, entry)
        validate_prefix_audit(case, prompt)
        cases.append(case)
    if len({c["id"] for c in cases}) != len(cases):
        raise AdmissionError("duplicate case IDs")
    final_clusters = set(reviews["grouping_review"].get("final_cluster_ids", []))
    approved_dev = set(reviews["grouping_review"]["dev_cluster_ids"])
    for b in BUDGETS:
        selected = [c for c in cases if c["budget"] == b]
        if (
            len(selected) != CASES_PER_BUDGET
            or len({c["cluster_id"] for c in selected}) != CASES_PER_BUDGET
            or len({c["example_id"] for c in selected}) != CASES_PER_BUDGET
        ):
            raise AdmissionError(
                "exactly 24 distinct DEV documents/examples per budget required"
            )
        if any(
            c["cluster_id"] not in approved_dev or c["cluster_id"] in final_clusters
            for c in selected
        ):
            raise AdmissionError("case not in reviewed DEV-only article partition")
    return manifest, cases
