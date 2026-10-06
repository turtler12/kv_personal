from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys


PATH = Path(__file__).parents[1] / "verify_results.py"
SPEC = importlib.util.spec_from_file_location("onetriangle_verify_results", PATH)
assert SPEC and SPEC.loader
verify = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = verify
SPEC.loader.exec_module(verify)


def test_custom_inputs_and_output_are_forwarded_as_resolved_paths(
    tmp_path: Path, monkeypatch
) -> None:
    dataset = tmp_path / "dataset.json"
    frozen = tmp_path / "freeze.json"
    checkpoint = tmp_path / "mapper.pt"
    output = tmp_path / "reports" / "verification.json"
    observed = {}

    def fake_recompute(root: Path, **paths: Path):
        observed["root"] = root
        observed.update(paths)
        return {"overall_acceptance_passed": True, "status": "accepted"}

    monkeypatch.setattr(verify, "_recompute", fake_recompute)
    result = verify.run(
        tmp_path,
        dataset=dataset,
        frozen_manifest=frozen,
        checkpoint=checkpoint,
        output=output,
    )

    assert result["status"] == "accepted"
    assert observed == {
        "root": tmp_path.resolve(),
        "dataset_path": dataset.resolve(),
        "frozen_path": frozen.resolve(),
        "mapper_path": checkpoint.resolve(),
    }
    assert output.is_file()


def test_cli_accepts_versioned_inputs_and_hash_helpers_are_stable(tmp_path: Path) -> None:
    args = verify.build_parser().parse_args(
        [
            str(tmp_path),
            "--dataset",
            "datasets-v4.json",
            "--frozen-manifest",
            "frozen-v4.json",
            "--checkpoint",
            "best-v4.pt",
            "--output",
            "verification-v4.json",
        ]
    )
    assert args.dataset == Path("datasets-v4.json")
    assert args.frozen_manifest == Path("frozen-v4.json")
    assert args.checkpoint == Path("best-v4.pt")
    assert args.output == Path("verification-v4.json")

    value = tmp_path / "value.bin"
    value.write_bytes(b"abc")
    assert verify._sha256(value) == hashlib.sha256(b"abc").hexdigest()
    assert verify._canonical_sha256({"b": 2, "a": 1}) == hashlib.sha256(
        b'{"a":1,"b":2}'
    ).hexdigest()
