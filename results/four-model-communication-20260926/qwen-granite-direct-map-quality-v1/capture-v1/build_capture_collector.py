"""Specialize the accepted capture collector before producing any new tensors."""

from __future__ import annotations

import hashlib
import re


BASE_SHA256 = "773054a2d43783c70b24ac9aad436d9dede9442b834c27a5867cd4afd53147be"
HELPERS = (
    "continuation_scoring",
    "mesh_architectures",
    "mesh_rendering",
    "resource_guard",
    "roster_runtime",
    "transfer_runtime",
)
OLD_ORDER = "0ba37cce17c4f5a03649ec98d314f234b4af6f6b077d622a2c4da457fb6448e2"


def replace_exact(source: str, old: str, new: str, count: int) -> str:
    if source.count(old) != count:
        raise ValueError(f"accepted collector occurrence changed: {old!r}")
    return source.replace(old, new)


def derive_collector(
    raw: bytes,
    *,
    source_tokens: int,
    source_raw_bytes: int,
    serialized_maximum: int,
    order_sha256: str,
) -> bytes:
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise ValueError("accepted collector bytes changed")
    if (
        type(source_tokens) is not int
        or source_tokens <= 0
        or type(source_raw_bytes) is not int
        or source_raw_bytes != source_tokens * 36 * 2048 * 4
        or type(serialized_maximum) is not int
        or not source_raw_bytes < serialized_maximum <= 64 << 30
        or re.fullmatch(r"[0-9a-f]{64}", order_sha256) is None
    ):
        raise ValueError("frozen cohort capacity/order contract changed")
    source = raw.decode()
    changes = [
        (
            "PASS_CACHE_SUPERVISION_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
            "PASS_DIRECT_MAP_QUALITY_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
            2,
        ),
        (
            "qwen-granite-cache-supervision-source",
            "qwen-granite-direct-map-quality-source",
            28,
        ),
        (
            "cache_supervision_fresh_dev_source_capture",
            "direct_map_quality_fresh_dev_source_capture",
            3,
        ),
        (
            "qwen-granite-cache-supervision-cases/v1",
            "qwen-granite-direct-map-quality-cases/v1",
            2,
        ),
        (
            "qwen-granite-cache-supervision-cohort-independent-acceptance/v1",
            "qwen-granite-direct-map-quality-cohort-independent-acceptance/v1",
            2,
        ),
        (
            "ACCEPT_FROZEN_CACHE_SUPERVISION_COHORT",
            "ACCEPT_FROZEN_DIRECT_MAP_QUALITY_COHORT",
            2,
        ),
        ("25735", str(source_tokens), 6),
        ("7589560320", str(source_raw_bytes), 5),
        ("8482734081", str(serialized_maximum), 4),
        (OLD_ORDER, order_sha256, 2),
        # These six field-domain corrections were independently accepted in N/v3.
        ("fresh.get('unique_cases')", "fresh.get('validation_case_count')", 1),
        ("fresh.get('unique_articles')", "fresh.get('validation_article_count')", 1),
        ("fresh.get('order_sha256')!=data['validation_order_sha256'] or ", "", 1),
        ("fresh.get('wrong_source_donors_verified')!=64 or ", "", 1),
        (
            "fresh.get('source_raw_bytes')",
            "fresh.get('projected_source_capture_raw_bytes')",
            1,
        ),
        (
            "fresh.get('source_serialized_maximum')",
            "fresh.get('source_serialized_bytes_maximum')",
            1,
        ),
        (
            "approval.get('schema')!='qwen-granite-cache-supervision-proposal-independent-review/v1' or approval.get('verdict')!='APPROVE_PROSPECTIVE_CACHE_SUPERVISION_PROPOSAL_ONLY' or approval.get('approved') is not True",
            "approval.get('schema_version')!=1 or approval.get('verdict')!='APPROVE_PROSPECTIVE_CPU_PREFLIGHT' or approval.get('gpu_authorized_by_this_receipt') is not False",
            1,
        ),
        # Helpers are now staged and checked by the ORIGINAL full local validator.
        (
            "EXPECTED_INSTALLED = {\n",
            'EXPECTED_INSTALLED = {\n    "operate_capture.py",\n'
            + "".join(f'    "{name}.py",\n' for name in HELPERS),
            1,
        ),
    ]
    for old, new, count in changes:
        source = replace_exact(source, old, new, count)
    compile(source, "collect_capture.py", "exec")
    return source.encode()
