"""Independent CPU replay for the immutable tiny Qwen MLP qualification."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import qualify_qwen_mlp_chunk_v1 as qualification


SCHEMA = "qwen-mlp-qualification-replay/v1"
QUALIFICATION_SCHEMA = qualification.SCHEMA
QUALIFICATION_DONE_SHA256: str | None = None
QUALIFICATION_RUNNER_SHA256 = (
    "a2b6567777f3f2ba1fc37ab6d9f890478ed7a7d816e722a1b027088a25526fda"
)
CHUNK_SOURCE_SHA256 = "ce90353213b4c27ea1a155a80bd76a7d5893e0639e822718dffcd2e73686c3d8"
POLICY_SHA256 = "e75e89d2a4ccc0e89fdbf30474572a8da12f58c3eb41f6a21eec8f1f3594ee6e"


def _sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _source_digests(value: Any) -> dict[str, dict[str, str]]:
    if not isinstance(value, dict) or set(value) != {"campaign", "installed_packages"}:
        raise ValueError("MLP qualification source inventory differs")
    result: dict[str, dict[str, str]] = {}
    for group in ("campaign", "installed_packages"):
        entries = value[group]
        if not isinstance(entries, Mapping) or not entries:
            raise ValueError("MLP qualification source group differs")
        digests: dict[str, str] = {}
        for name, item in entries.items():
            if (
                not isinstance(name, str)
                or not isinstance(item, Mapping)
                or set(item) != {"path", "sha256"}
                or not isinstance(item["path"], str)
                or not Path(item["path"]).is_absolute()
                or not _sha256(item["sha256"])
            ):
                raise ValueError("MLP qualification source entry differs")
            digests[name] = item["sha256"]
        result[group] = digests
    return result


def _read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def verify_qwen_mlp_qualification(
    done_path: Path,
    expected_sha256: str,
    *,
    frozen_done_sha256: str | None = None,
) -> dict[str, Any]:
    """Rehash all terminals and eight raw reports, then replay source admission.

    ``frozen_done_sha256`` is injectable only so a caller's already-frozen
    deployment source can supply its literal pin.  Omitting it uses this
    module's prospective sentinel and therefore fails closed until populated.
    """

    done_pin = QUALIFICATION_DONE_SHA256 if frozen_done_sha256 is None else frozen_done_sha256
    if not _sha256(done_pin):
        raise ValueError("MLP qualification DONE pin is unresolved")
    if expected_sha256 != done_pin:
        raise ValueError("MLP qualification DONE argument differs from frozen pin")
    runner = Path(qualification.__file__).resolve()
    chunk = Path(qualification.chunking.__file__).resolve()
    if (
        qualification.sha(runner) != QUALIFICATION_RUNNER_SHA256
        or qualification.sha(chunk) != CHUNK_SOURCE_SHA256
        or qualification.CHUNK_SOURCE_SHA256 != CHUNK_SOURCE_SHA256
        or qualification.hash_json(qualification.POLICY) != POLICY_SHA256
    ):
        raise ValueError("MLP qualification runner, helper, or policy pin differs")
    folder = done_path.parent
    if (
        done_path.name != "DONE.json"
        or qualification.sha(done_path) != expected_sha256
        or any((folder / name).exists() for name in ("FAILED.json", "PARTIAL.json"))
    ):
        raise ValueError("MLP qualification did not complete cleanly")
    terminals = {
        name: folder / name for name in ("DONE.json", "RESULT.json", "RESERVED.json")
    }
    if any(not path.is_file() or path.is_symlink() for path in terminals.values()):
        raise ValueError("MLP qualification terminal evidence differs")
    done, result, reservation = (_read(path) for path in terminals.values())
    current_sources = qualification.source_index()
    for value in (done, result, reservation):
        if value.get("schema_version") != QUALIFICATION_SCHEMA or any(
            value.get(key) is not flag for key, flag in qualification.FLAGS.items()
        ):
            raise ValueError("MLP qualification schema or flags differ")
    historical_sources = reservation.get("sources")
    if (
        reservation.get("status") != "reserved"
        or _source_digests(historical_sources) != _source_digests(current_sources)
        or reservation.get("policy") != qualification.POLICY
        or reservation.get("policy_sha256") != POLICY_SHA256
        or result.get("status") != "comparisons_passed"
        or result.get("sources") != historical_sources
        or result.get("policy") != qualification.POLICY
        or result.get("policy_sha256") != POLICY_SHA256
        or result.get("comparisons_passed") is not True
        or done.get("status") != "tiny_mlp_operation_qualified"
        or done.get("comparisons_passed") is not True
        or done.get("configurations") != 8
        or done.get("policy_sha256") != POLICY_SHA256
        or done.get("result_sha256") != qualification.sha(terminals["RESULT.json"])
        or done.get("reservation_sha256")
        != qualification.sha(terminals["RESERVED.json"])
        or result.get("reservation_sha256") != done.get("reservation_sha256")
    ):
        raise ValueError("MLP qualification terminal chain differs")
    records = result.get("records")
    configurations = qualification.configurations()
    report_hashes = result.get("reports_sha256")
    report_names = {f"configuration-{index:02d}.json" for index in range(8)}
    reports = folder / "reports"
    if (
        not isinstance(records, list)
        or len(records) != 8
        or [record.get("config") for record in records] != configurations
        or any(record.get("comparisons_passed") is not True for record in records)
        or not isinstance(report_hashes, dict)
        or set(report_hashes) != report_names
        or done.get("reports_sha256") != report_hashes
        or reports.is_symlink()
        or not reports.is_dir()
        or {path.name for path in reports.iterdir()} != report_names
    ):
        raise ValueError("MLP qualification matrix or report inventory differs")
    for index, record in enumerate(records):
        path = reports / f"configuration-{index:02d}.json"
        stored = (
            _read(path)
            if path.is_file() and not path.is_symlink()
            else None
        )
        if (
            stored != {"schema_version": QUALIFICATION_SCHEMA, **record}
            or qualification.sha(path) != report_hashes[path.name]
        ):
            raise ValueError("MLP qualification raw report binding differs")
    chronology = (reservation.get("started"), result.get("finished"), done.get("finished"))
    if any(
        type(value) not in (int, float) or not math.isfinite(value)
        for value in chronology
    ):
        raise ValueError("MLP qualification chronology is invalid")
    if list(chronology) != sorted(chronology) or qualification.source_index() != current_sources:
        raise ValueError("MLP qualification chronology or source replay differs")
    return {
        "schema_version": SCHEMA,
        "done_sha256": expected_sha256,
        "result_sha256": done["result_sha256"],
        "reservation_sha256": done["reservation_sha256"],
        "reports_sha256": report_hashes,
        "source_sha256": historical_sources,
        "current_runtime_source_sha256": current_sources,
        "policy_sha256": POLICY_SHA256,
        "qualification_runner_sha256": QUALIFICATION_RUNNER_SHA256,
        "chunk_source_sha256": CHUNK_SOURCE_SHA256,
        "configurations": 8,
        "tiny_operation_only": True,
        "not_public_model_capacity": True,
    }


def verify_mlp_qualification(
    done_path: Path,
    expected_sha256: str,
    *,
    frozen_done_sha256: str | None = None,
) -> dict[str, Any]:
    """Compatibility name for capacity/probe admission callers."""

    return verify_qwen_mlp_qualification(
        done_path,
        expected_sha256,
        frozen_done_sha256=frozen_done_sha256,
    )
