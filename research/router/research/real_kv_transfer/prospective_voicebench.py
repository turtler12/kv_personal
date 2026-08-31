# pyright: reportMissingImports=false
"""Fail-closed contracts for the prospective VoiceBench Ultravox evaluation.

This module keeps manifest and Parquet *metadata* validation separate from the
one function that opens a selected row. Importing it never imports PyArrow,
Torch, Transformers, or a dataset loader.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

DATASET_ID = "hlt-lab/voicebench"
DATASET_REVISION = "b02edcef1330480be3a11bd6f7434ac32f05ad08"
MANIFEST_SCHEMA = "ultravox-audio-prospective-sample/v1"
SELECTION_PREFIX = "ultravox-audio-20260831-v1"
SUBSETS = ("mmsu", "bbh", "ifeval")
ROWS_PER_SUBSET = 64
SELECTION_SHA_RE = re.compile(r"[0-9a-f]{64}")
OFFICIAL_SCORE_SCHEMA = "ultravox-voicebench-official-scores/v1"
DEFAULT_ACCEPTANCE_ARMS = ("native70", "native8", "transfer70to8")
OFFICIAL_EVALUATOR_REPOSITORY = "https://github.com/MatthewCYM/VoiceBench"
OFFICIAL_EVALUATOR_COMMIT = "3c3b0d3a7a956f745305eb348f5e03ce7ec73dad"
OFFICIAL_EVALUATOR_FILES: Mapping[str, str] = {
    "src/evaluator/__init__.py": "cd903317ed2a33594e8212a054e8350775cdad2e0b5d554c66ffeb238a7e8c82",
    "src/evaluator/base.py": "82e69f081bd3c5c41514d4156ff86bcdad80806e8a4582f51f6be0b3d78c52dc",
    "src/evaluator/open.py": "17ec77402aeae67e25946151daf34a18e94c58247e095522f64715027775f552",
    "src/evaluator/qa.py": "53c2658536e9c8e63c69ca05281a909d3d0c33cc9c3624b2fc867cbaa9c86a1e",
    "src/evaluator/harm.py": "0a70a527f60c3e5e3ead517a348a46ed46104c4bcb5c42febc68e056c8398031",
    "src/evaluator/mcq.py": "10b1d0287222f7a48a8277feb6d5ed643fbe7c9c8946e7d2fdc3e4c299b73559",
    "src/evaluator/bbh.py": "b2b5b7960c47af7c941956fed65fd2d1ef346d4cf0b6800bbbe22903edd4b5c2",
    "src/evaluator/ifeval.py": "d43f8c7e3273523c2a88de542179c5b137d08fb8c2b0b4085b32c48a51c70924",
    "src/evaluator/instruction_following_eval/instructions_registry.py": "8c8a9810e53b0755c405d0ec76f2f2bbcc965e42c41765772c070d04dc45176d",
    "src/evaluator/instruction_following_eval/instructions.py": "ac8af03812e0b2e19431c0664812cdf27d37a702e84feda71273b5d4d99c7be0",
    "src/evaluator/instruction_following_eval/instructions_util.py": "c15ce8f341cec041a687271885b223b49999b2e839962b8ee9ac2a898b87ba94",
}
OFFICIAL_SCORING_MODES: Mapping[str, str] = {
    "mmsu": "official_voicebench_mcq_seeded_random_fallback",
    "bbh": "official_voicebench_bbh_seeded_random_fallback",
    "ifeval": "official_voicebench_ifeval_strict_and_loose",
}

REQUIRED_COLUMNS: Mapping[str, frozenset[str]] = {
    "mmsu": frozenset({"audio", "prompt", "reference", "question_id"}),
    "bbh": frozenset({"audio", "prompt", "reference", "id"}),
    "ifeval": frozenset(
        {"audio", "key", "prompt", "instruction_id_list", "kwargs"}
    ),
}


@dataclass(frozen=True, slots=True)
class FrozenFile:
    relative_path: str
    byte_count: int
    row_count: int
    sha256: str


@dataclass(frozen=True, slots=True)
class FrozenRow:
    subset: str
    relative_path: str
    offset: int
    identity: str
    selection_sha256: str


@dataclass(frozen=True, slots=True)
class FrozenSample:
    manifest_path: Path
    manifest_sha256: str
    materialized_at_utc: str
    files: tuple[FrozenFile, ...]
    rows: tuple[FrozenRow, ...]

    def files_for(self, subset: str) -> tuple[FrozenFile, ...]:
        return tuple(file for file in self.files if file.relative_path.startswith(f"{subset}/"))

    def rows_for(self, subset: str) -> tuple[FrozenRow, ...]:
        return tuple(row for row in self.rows if row.subset == subset)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selection_sha256(subset: str, identity: str) -> str:
    return hashlib.sha256(
        f"{SELECTION_PREFIX}|{subset}|{identity}".encode()
    ).hexdigest()


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _integer(value: Any, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _safe_relative_path(value: Any, subset: str) -> str:
    if not isinstance(value, str):
        raise ValueError("manifest file path must be a string")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or "\\" in value
        or ".." in path.parts
        or path.parts[:1] != (subset,)
        or len(path.parts) != 2
        or path.suffix != ".parquet"
    ):
        raise ValueError(f"unsafe or out-of-subset Parquet path: {value!r}")
    return value


def _parse_identity(value: Any, subset: str) -> tuple[str, int]:
    if not isinstance(value, str) or ":" not in value:
        raise ValueError(f"invalid row identity: {value!r}")
    relative, offset_text = value.rsplit(":", 1)
    relative = _safe_relative_path(relative, subset)
    if not offset_text.isascii() or not offset_text.isdigit():
        raise ValueError(f"invalid row offset in identity: {value!r}")
    return relative, int(offset_text)


def _selected_from_file_metadata(
    subset: str, files: Iterable[FrozenFile]
) -> tuple[tuple[str, str], ...]:
    candidates = []
    for file in files:
        for offset in range(file.row_count):
            identity = f"{file.relative_path}:{offset}"
            candidates.append((identity, selection_sha256(subset, identity)))
    candidates.sort(key=lambda item: (item[1], item[0]))
    return tuple(candidates[:ROWS_PER_SUBSET])


def load_frozen_sample(path: Path) -> FrozenSample:
    """Load and fully validate the metadata-only selection manifest.

    Selection is recomputed from file row counts, so a manifest cannot silently
    substitute a hand-picked identity while retaining a valid per-row hash.
    """

    manifest_path = path.expanduser().resolve()
    raw = manifest_path.read_bytes()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid frozen manifest JSON: {error}") from error
    root = _mapping(payload, "manifest")

    expected_scalars = {
        "schema_version": MANIFEST_SCHEMA,
        "content_opened": False,
        "metadata_only": True,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "selection_prefix": SELECTION_PREFIX,
        "rows_per_subset": ROWS_PER_SUBSET,
    }
    for field, expected in expected_scalars.items():
        if root.get(field) != expected:
            raise ValueError(
                f"manifest {field} must be {expected!r}, got {root.get(field)!r}"
            )
    materialized = root.get("materialized_at_utc")
    if not isinstance(materialized, str) or not materialized:
        raise ValueError("manifest materialized_at_utc must be a non-empty string")

    subsets = _mapping(root.get("subsets"), "manifest subsets")
    if set(subsets) != set(SUBSETS):
        raise ValueError(f"manifest subsets must be exactly {list(SUBSETS)!r}")

    all_files: list[FrozenFile] = []
    all_rows: list[FrozenRow] = []
    seen_paths: set[str] = set()
    seen_identities: set[str] = set()
    for subset in SUBSETS:
        section = _mapping(subsets[subset], f"subset {subset}")
        raw_files = section.get("files")
        raw_rows = section.get("selected_rows")
        if not isinstance(raw_files, list) or not raw_files:
            raise ValueError(f"{subset} files must be a non-empty list")
        if not isinstance(raw_rows, list) or len(raw_rows) != ROWS_PER_SUBSET:
            raise ValueError(
                f"{subset} selected_rows must contain exactly {ROWS_PER_SUBSET} rows"
            )

        subset_files: list[FrozenFile] = []
        for ordinal, value in enumerate(raw_files):
            item = _mapping(value, f"{subset} file {ordinal}")
            relative = _safe_relative_path(item.get("path"), subset)
            if relative in seen_paths:
                raise ValueError(f"duplicate manifest file path: {relative}")
            seen_paths.add(relative)
            digest = item.get("sha256")
            if not isinstance(digest, str) or SELECTION_SHA_RE.fullmatch(digest) is None:
                raise ValueError(f"invalid SHA-256 for {relative}")
            file = FrozenFile(
                relative_path=relative,
                byte_count=_integer(item.get("bytes"), f"{relative} bytes", minimum=1),
                row_count=_integer(item.get("rows"), f"{relative} rows", minimum=1),
                sha256=digest,
            )
            subset_files.append(file)
            all_files.append(file)

        available = _integer(
            section.get("available_rows"), f"{subset} available_rows", minimum=1
        )
        if available != sum(file.row_count for file in subset_files):
            raise ValueError(f"{subset} available_rows does not match file row counts")
        if available < ROWS_PER_SUBSET:
            raise ValueError(f"{subset} has fewer than {ROWS_PER_SUBSET} available rows")

        subset_rows: list[FrozenRow] = []
        file_counts = {file.relative_path: file.row_count for file in subset_files}
        for ordinal, value in enumerate(raw_rows):
            item = _mapping(value, f"{subset} selected row {ordinal}")
            identity = item.get("identity")
            relative, offset = _parse_identity(identity, subset)
            if relative not in file_counts or offset >= file_counts[relative]:
                raise ValueError(f"selected identity is outside manifest file bounds: {identity}")
            if identity in seen_identities:
                raise ValueError(f"duplicate selected identity: {identity}")
            seen_identities.add(identity)
            expected_digest = selection_sha256(subset, identity)
            if item.get("selection_sha256") != expected_digest:
                raise ValueError(f"selection hash mismatch for {identity}")
            subset_rows.append(
                FrozenRow(subset, relative, offset, identity, expected_digest)
            )

        observed = tuple((row.identity, row.selection_sha256) for row in subset_rows)
        expected = _selected_from_file_metadata(subset, subset_files)
        if observed != expected:
            raise ValueError(
                f"{subset} selected rows are not the frozen deterministic selection"
            )
        all_rows.extend(subset_rows)

    return FrozenSample(
        manifest_path=manifest_path,
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        materialized_at_utc=materialized,
        files=tuple(all_files),
        rows=tuple(all_rows),
    )


def audit_dataset_metadata(
    sample: FrozenSample, data_root: Path, *, verify_file_hashes: bool = True
) -> dict[str, Any]:
    """Verify local files, Parquet footer metadata, and schemas without reading rows."""

    import pyarrow.parquet as pq

    root = data_root.expanduser().resolve()
    expected_paths = {file.relative_path for file in sample.files}
    observed_paths = {
        path.relative_to(root).as_posix()
        for subset in SUBSETS
        for path in (root / subset).glob("*.parquet")
    }
    if observed_paths != expected_paths:
        missing = sorted(expected_paths - observed_paths)
        extra = sorted(observed_paths - expected_paths)
        raise ValueError(f"dataset file set mismatch; missing={missing}, extra={extra}")

    schemas: dict[str, list[str]] = {}
    for file in sample.files:
        path = (root / file.relative_path).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError(f"manifest file escapes or is absent from data root: {file.relative_path}")
        if path.stat().st_size != file.byte_count:
            raise ValueError(f"byte-count mismatch for {file.relative_path}")
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows != file.row_count:
            raise ValueError(f"Parquet row-count mismatch for {file.relative_path}")
        names = set(parquet.schema_arrow.names)
        subset = file.relative_path.split("/", 1)[0]
        missing_columns = REQUIRED_COLUMNS[subset] - names
        if missing_columns:
            raise ValueError(
                f"{file.relative_path} is missing columns {sorted(missing_columns)!r}"
            )
        schemas[file.relative_path] = sorted(names)
        if verify_file_hashes and sha256_file(path) != file.sha256:
            raise ValueError(f"file SHA-256 mismatch for {file.relative_path}")

    return {
        "manifest_sha256": sample.manifest_sha256,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "metadata_only": True,
        "file_count": len(sample.files),
        "selected_row_count": len(sample.rows),
        "selected_by_subset": {
            subset: len(sample.rows_for(subset)) for subset in SUBSETS
        },
        "schemas": schemas,
        "file_hashes_verified": verify_file_hashes,
    }


def read_selected_row(data_root: Path, row: FrozenRow) -> dict[str, Any]:
    """Open one selected row during the explicitly unlocked final run.

    Parquet only offers row-group reads. This locates the containing row group,
    returns exactly one row to the caller, and discards the rest of that group.
    Callers must run :func:`audit_dataset_metadata` before invoking this function.
    """

    import pyarrow.parquet as pq

    path = data_root.expanduser().resolve() / row.relative_path
    parquet = pq.ParquetFile(path)
    remaining = row.offset
    for row_group in range(parquet.num_row_groups):
        count = parquet.metadata.row_group(row_group).num_rows
        if remaining < count:
            columns = sorted(REQUIRED_COLUMNS[row.subset])
            table = parquet.read_row_group(row_group, columns=columns).slice(remaining, 1)
            records = table.to_pylist()
            if len(records) != 1:
                raise RuntimeError(f"failed to materialize selected identity {row.identity}")
            return records[0]
        remaining -= count
    raise IndexError(f"selected identity is outside Parquet metadata bounds: {row.identity}")


def diagnostic_score(subset: str, output: str, record: Mapping[str, Any]) -> dict[str, Any]:
    """Return generation-time diagnostics that cannot drive acceptance.

    Official scores are produced only by ``score_prospective_voicebench.py``
    after all generations are complete and the pinned evaluator is verified.
    """

    if subset == "mmsu":
        prediction_match = re.search(r"(?<![A-Z])[ABCD](?![A-Z])", output.upper())
        prediction = prediction_match.group(0) if prediction_match else None
        reference = str(record["reference"]).strip().upper()
        return {
            "status": "diagnostic_only",
            "metric": "strict_multiple_choice_letter_match",
            "prediction": prediction,
            "reference": reference,
            "success": prediction == reference,
        }
    if subset in {"bbh", "ifeval"}:
        return {
            "status": "awaiting_official_postrun_scorer",
            "metric": None,
            "success": None,
            "limitation": (
                "acceptance requires the hash-pinned official VoiceBench scorer"
            ),
        }
    raise ValueError(f"unsupported prospective subset: {subset}")


def _response_sha256(output: str) -> str:
    return hashlib.sha256(output.encode()).hexdigest()


def _require_close(actual: Any, expected: float, label: str) -> None:
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        raise ValueError(f"{label} must be numeric")
    if not math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{label} mismatch: artifact={actual!r}, computed={expected!r}")


def _official_aggregate(
    subset: str, arm_scores: Sequence[Mapping[str, Any]]
) -> dict[str, float]:
    if subset in {"mmsu", "bbh"}:
        accuracy = 100.0 * sum(bool(score["success"]) for score in arm_scores) / len(
            arm_scores
        )
        result = {"acc": accuracy}
        if subset == "mmsu":
            result["fail"] = 100.0 * sum(
                bool(score["random_fallback"]) for score in arm_scores
            ) / len(arm_scores)
        return result
    strict_prompt = sum(bool(score["strict_prompt"]) for score in arm_scores) / len(
        arm_scores
    )
    loose_prompt = sum(bool(score["loose_prompt"]) for score in arm_scores) / len(
        arm_scores
    )
    strict_flags = [
        value for score in arm_scores for value in score["strict_instruction_list"]
    ]
    loose_flags = [
        value for score in arm_scores for value in score["loose_instruction_list"]
    ]
    strict_instruction = sum(strict_flags) / len(strict_flags)
    loose_instruction = sum(loose_flags) / len(loose_flags)
    return {
        "strict-prompt": strict_prompt,
        "strict-instruction": strict_instruction,
        "loose-prompt": loose_prompt,
        "loose-instruction": loose_instruction,
        "final": (
            strict_prompt + strict_instruction + loose_prompt + loose_instruction
        )
        / 4.0,
    }


def load_official_score_artifact(
    path: Path,
    *,
    expected_sha256: str,
    manifest_sha256: str,
    rows_jsonl_sha256: str,
    generated_rows: Sequence[Mapping[str, Any]],
    arms: Sequence[str] = DEFAULT_ACCEPTANCE_ARMS,
) -> dict[str, Any]:
    """Validate scores produced by the exact pinned upstream VoiceBench checkout.

    The upstream evaluator has large, partly unpinned NLP dependencies and uses
    random fallbacks for unparsed MMSU/BBH answers. It is therefore not vendored
    into this runtime. A separate scorer must seed Python ``random`` with
    20260831 before each arm, preserve per-row decisions, and emit this artifact.
    """

    artifact_path = path.expanduser().resolve()
    if sha256_file(artifact_path) != expected_sha256:
        raise ValueError("official score artifact SHA-256 mismatch")
    root = _mapping(json.loads(artifact_path.read_text()), "official score artifact")
    if root.get("schema_version") != OFFICIAL_SCORE_SCHEMA:
        raise ValueError("unsupported official score artifact schema")
    if root.get("manifest_sha256") != manifest_sha256:
        raise ValueError("official scores target a different frozen manifest")
    if root.get("rows_jsonl_sha256") != rows_jsonl_sha256:
        raise ValueError("official scores target different generated outputs")

    provenance = _mapping(root.get("evaluator"), "official evaluator provenance")
    if provenance.get("repository") != OFFICIAL_EVALUATOR_REPOSITORY:
        raise ValueError("official evaluator repository mismatch")
    if provenance.get("commit") != OFFICIAL_EVALUATOR_COMMIT:
        raise ValueError("official evaluator commit mismatch")
    if provenance.get("source_sha256") != dict(OFFICIAL_EVALUATOR_FILES):
        raise ValueError("official evaluator source hashes mismatch")
    if provenance.get("python_random_seed_per_arm") != 20260831:
        raise ValueError("official evaluator random fallback seed must be 20260831")
    packages = _mapping(provenance.get("runtime_packages"), "evaluator packages")
    required_packages = {
        "python",
        "numpy",
        "loguru",
        "absl-py",
        "immutabledict",
        "langdetect",
        "nltk",
    }
    if set(packages) != required_packages or not all(
        isinstance(value, str) and value for value in packages.values()
    ):
        raise ValueError("official evaluator runtime package versions are incomplete")
    if root.get("scoring_modes") != dict(OFFICIAL_SCORING_MODES):
        raise ValueError("official scoring modes are incomplete")

    raw_scores = root.get("rows")
    if not isinstance(raw_scores, list) or len(raw_scores) != len(generated_rows):
        raise ValueError("official score rows must match every generated row")
    arms = tuple(arms)
    if not arms or len(set(arms)) != len(arms):
        raise ValueError("official score arms must be nonempty and unique")
    validated_rows: list[dict[str, Any]] = []
    for generated, raw_score in zip(generated_rows, raw_scores, strict=True):
        scored = _mapping(raw_score, "official score row")
        identity = generated.get("identity")
        subset = generated.get("subset")
        if scored.get("identity") != identity or scored.get("subset") != subset:
            raise ValueError("official score row identity/order mismatch")
        raw_arms = _mapping(scored.get("arms"), f"scores for {identity}")
        if set(raw_arms) != set(arms):
            raise ValueError(f"official score arms are incomplete for {identity}")
        validated_arms: dict[str, dict[str, Any]] = {}
        instruction_count = (
            len(generated["row"]["instruction_id_list"])
            if subset == "ifeval"
            else None
        )
        for arm in arms:
            arm_score = dict(_mapping(raw_arms[arm], f"{identity} {arm} score"))
            if arm_score.get("scoring_mode") != OFFICIAL_SCORING_MODES[subset]:
                raise ValueError(f"official scoring mode mismatch for {identity} {arm}")
            output = generated["arms"][arm]["quality"]["output"]
            if arm_score.get("response_sha256") != _response_sha256(output):
                raise ValueError(f"official score response hash mismatch for {identity} {arm}")
            if subset in {"mmsu", "bbh"}:
                if not isinstance(arm_score.get("success"), bool):
                    raise ValueError(f"official success must be boolean for {identity} {arm}")
                if subset == "mmsu" and not isinstance(
                    arm_score.get("random_fallback"), bool
                ):
                    raise ValueError(
                        f"official MMSU fallback flag must be boolean for {identity} {arm}"
                    )
            elif subset == "ifeval":
                for name in ("strict_instruction_list", "loose_instruction_list"):
                    flags = arm_score.get(name)
                    if (
                        not isinstance(flags, list)
                        or len(flags) != instruction_count
                        or not all(isinstance(value, bool) for value in flags)
                    ):
                        raise ValueError(f"invalid {name} for {identity} {arm}")
                for name, list_name in (
                    ("strict_prompt", "strict_instruction_list"),
                    ("loose_prompt", "loose_instruction_list"),
                ):
                    if arm_score.get(name) is not all(arm_score[list_name]):
                        raise ValueError(f"{name} disagrees with instruction flags")
                arm_score["success"] = arm_score["strict_prompt"]
            else:
                raise ValueError(f"unexpected scored subset: {subset!r}")
            validated_arms[arm] = arm_score
        validated_rows.append(
            {"identity": identity, "subset": subset, "arms": validated_arms}
        )

    aggregates = _mapping(root.get("aggregates"), "official aggregates")
    if set(aggregates) != set(SUBSETS):
        raise ValueError("official aggregate subsets are incomplete")
    for subset in SUBSETS:
        subset_aggregates = _mapping(aggregates[subset], f"{subset} aggregates")
        if set(subset_aggregates) != set(arms):
            raise ValueError(f"official aggregate arms are incomplete for {subset}")
        for arm in arms:
            scores = [
                row["arms"][arm] for row in validated_rows if row["subset"] == subset
            ]
            if len(scores) != ROWS_PER_SUBSET:
                raise ValueError(f"official scores must contain 64 {subset} rows")
            computed = _official_aggregate(subset, scores)
            reported = _mapping(
                subset_aggregates[arm], f"{subset} {arm} aggregate"
            )
            if set(reported) != set(computed):
                raise ValueError(f"official aggregate fields mismatch for {subset} {arm}")
            for metric, expected in computed.items():
                _require_close(
                    reported[metric], expected, f"{subset} {arm} {metric}"
                )

    return {
        "artifact_path": str(artifact_path),
        "artifact_sha256": expected_sha256,
        "evaluator": dict(provenance),
        "rows": validated_rows,
        "aggregates": dict(aggregates),
    }


def _wilson(successes: int, total: int) -> list[float]:
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    half = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return [center - half, center + half]


def _percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def official_acceptance_summary(
    scored_rows: Sequence[Mapping[str, Any]],
    *,
    bootstrap_seed: int = 20260831,
    bootstrap_resamples: int = 10_000,
    arms: Sequence[str] = DEFAULT_ACCEPTANCE_ARMS,
    native_target_arm: str = "native8",
    transfer_arm: str = "transfer70to8",
) -> dict[str, Any]:
    """Compute the preregistered macro and paired bootstrap from official rows."""

    if bootstrap_resamples <= 0:
        raise ValueError("bootstrap_resamples must be positive")
    arms = tuple(arms)
    if (
        not arms
        or len(set(arms)) != len(arms)
        or native_target_arm not in arms
        or transfer_arm not in arms
    ):
        raise ValueError("invalid acceptance arm contract")
    by_subset: dict[str, list[Mapping[str, Any]]] = {}
    result: dict[str, Any] = {"subsets": {}, "macro": {}}
    for subset in SUBSETS:
        rows = [row for row in scored_rows if row["subset"] == subset]
        if len(rows) != ROWS_PER_SUBSET:
            raise ValueError(f"acceptance summary requires exactly 64 {subset} rows")
        by_subset[subset] = rows
        result["subsets"][subset] = {}
        for arm in arms:
            successes = sum(bool(row["arms"][arm]["success"]) for row in rows)
            result["subsets"][subset][arm] = {
                "successes": successes,
                "total": len(rows),
                "accuracy": successes / len(rows),
                "wilson_95": _wilson(successes, len(rows)),
            }
    for arm in arms:
        result["macro"][arm] = sum(
            result["subsets"][subset][arm]["accuracy"] for subset in SUBSETS
        ) / len(SUBSETS)

    generator = random.Random(bootstrap_seed)
    deltas = []
    for _ in range(bootstrap_resamples):
        subset_deltas = []
        for subset in SUBSETS:
            rows = by_subset[subset]
            indices = [generator.randrange(len(rows)) for _ in rows]
            subset_deltas.append(
                sum(
                    int(rows[index]["arms"][transfer_arm]["success"])
                    - int(rows[index]["arms"][native_target_arm]["success"])
                    for index in indices
                )
                / len(rows)
            )
        deltas.append(sum(subset_deltas) / len(SUBSETS))
    observed_delta = result["macro"][transfer_arm] - result["macro"][native_target_arm]
    result[f"paired_delta_{transfer_arm}_vs_{native_target_arm}"] = {
        "estimate": observed_delta,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_resamples": bootstrap_resamples,
        "confidence_interval_95": [
            _percentile(deltas, 0.025),
            _percentile(deltas, 0.975),
        ],
        "excludes_zero_in_favor_of_transfer": _percentile(deltas, 0.025) > 0.0,
    }
    result["acceptance_metric_available"] = True
    return result
