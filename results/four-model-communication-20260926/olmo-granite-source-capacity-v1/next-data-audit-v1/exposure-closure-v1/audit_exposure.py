"""Close the frozen candidate cohort against historical article metadata.

This audit never selects cases.  It replays article identities from the exact
inputs bound by the original audit and supplements them with authoritative
case/exclusion/provenance/selection metadata that can carry plural identities.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


HERE = Path(__file__).resolve().parent
AUDIT_ROOT = HERE.parent
RESULTS = AUDIT_ROOT.parent.parent
SELECTION = AUDIT_ROOT / "candidate-selection-audit-v1.json"
AUDIT_SEED = 2026100215
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
SINGULAR_KEYS = {"article_sha256", "case_article_sha256", "donor_article_sha256"}
PLURAL_KEYS = {
    "article_sha256s",
    "candidate_article_sha256s",
    "historical_article_sha256s",
    "exposed_article_sha256s",
}
AUTHORITATIVE_NAMES = {
    "cases-v1.json",
    "exclusions-v1.json",
    "provenance-v1.json",
    "selection-v1.json",
}


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            size += len(block)
            digest.update(block)
    return {"path": str(path.resolve()), "bytes": size, "sha256": digest.hexdigest()}


def _article(value: Any) -> str | None:
    if (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    ):
        return value
    return None


def article_identities(value: Any) -> set[str]:
    """Extract only explicitly named article identities, never outcome values."""

    found: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if key in SINGULAR_KEYS:
                article = _article(child)
                if article is not None:
                    found.add(article)
            elif key in PLURAL_KEYS and isinstance(child, list):
                found.update(article for item in child if (article := _article(item)))
            elif isinstance(child, (dict, list)):
                found.update(article_identities(child))
    elif isinstance(value, list):
        for child in value:
            if isinstance(child, (dict, list)):
                found.update(article_identities(child))
    return found


def identities_from_path(path: Path) -> set[str]:
    if path.suffix == ".jsonl":
        found: set[str] = set()
        with path.open(encoding="utf-8", errors="strict") as stream:
            for line_number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        found.update(article_identities(json.loads(line)))
                    except json.JSONDecodeError as error:
                        raise ValueError(f"invalid JSONL {path}:{line_number}") from error
        return found
    with path.open(encoding="utf-8", errors="strict") as stream:
        return article_identities(json.load(stream))


def input_paths(selection: dict[str, Any]) -> tuple[list[Path], set[Path]]:
    bound: set[Path] = set()
    for row in selection["exposure_manifest_inputs"]:
        path = Path(row["path"]).resolve()
        if path.suffix in {".json", ".jsonl"}:
            bound.add(path)
    discovered = {
        path.resolve()
        for path in RESULTS.rglob("*.json")
        if path.is_file()
        and not path.is_symlink()
        and path.name in AUTHORITATIVE_NAMES
        and AUDIT_ROOT not in path.resolve().parents
    }
    return sorted(bound | discovered), bound


def audit(selection_path: Path = SELECTION) -> dict[str, Any]:
    selection_raw = selection_path.read_bytes()
    selection = json.loads(selection_raw)
    if (
        selection.get("schema") != "olmo-granite-next-dev-candidate-selection-audit/v1"
        or selection.get("audit_seed") != AUDIT_SEED
        or selection.get("selection_outcome_blind") is not True
        or any(selection.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("candidate selection identity changed")
    cases = selection.get("candidate_cases")
    articles = selection.get("candidate_article_sha256s")
    if (
        not isinstance(cases, list)
        or len(cases) != 64
        or not isinstance(articles, list)
        or articles != [row.get("article_sha256") for row in cases]
        or len(set(articles)) != 64
        or selection.get("candidate_case_ids_sha256")
        != canonical([row.get("id") for row in cases])
        or selection.get("candidate_article_list_sha256") != canonical(articles)
    ):
        raise ValueError("frozen candidate cohort changed")

    expected_bound = {
        Path(row["path"]).resolve(): row for row in selection["exposure_manifest_inputs"]
    }
    paths, originally_bound = input_paths(selection)
    historical: set[str] = set()
    inputs: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"historical metadata unavailable: {path}")
        current = binding(path)
        original = expected_bound.get(path)
        if original is not None and any(current[key] != original[key] for key in ("bytes", "sha256")):
            raise ValueError(f"historical metadata changed after selection: {path}")
        found = identities_from_path(path)
        historical.update(found)
        inputs.append(
            {
                **current,
                "article_identities": len(found),
                "originally_bound": path in originally_bound,
                "authoritative_name": path.name in AUTHORITATIVE_NAMES,
            }
        )

    overlap = sorted(set(articles) & historical)
    if overlap:
        raise ValueError(f"candidate articles were historically exposed: {overlap}")
    return {
        "schema": "olmo-granite-next-dev-exposure-closure/v1",
        "candidate_selection": {
            "path": str(selection_path.resolve()),
            "bytes": len(selection_raw),
            "sha256": hashlib.sha256(selection_raw).hexdigest(),
        },
        "audit_seed": AUDIT_SEED,
        "candidate_case_ids": [row["id"] for row in cases],
        "candidate_case_ids_sha256": canonical([row["id"] for row in cases]),
        "candidate_article_sha256s": articles,
        "candidate_article_list_sha256": canonical(articles),
        "candidate_cases_preserved_in_exact_order": True,
        "selection_reperformed": False,
        "historical_metadata_inputs": inputs,
        "historical_metadata_input_count": len(inputs),
        "original_exposure_bindings_replayed": len(originally_bound),
        "historical_article_identities": len(historical),
        "historical_article_identities_sha256": canonical(sorted(historical)),
        "candidate_historical_overlap": overlap,
        "candidate_historical_overlap_count": 0,
        "singular_identity_keys": sorted(SINGULAR_KEYS),
        "plural_identity_keys": sorted(PLURAL_KEYS),
        "arbitrary_size_skip_used": False,
        "outcome_fields_read_for_selection": False,
        "availability_only": True,
        "model_forward_performed": False,
        "dev_evaluation_performed": False,
        "gpu_used": False,
        "network_used": False,
        **FLAGS,
    }


def _atomic_write(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, default=SELECTION)
    parser.add_argument("--output", type=Path, default=HERE / "exposure-closure-v1.json")
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = audit(args.selection)
    _atomic_write(args.output, result)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "historical_articles": result["historical_article_identities"],
                "candidate_overlap": 0,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
