from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import types
import typing

import pytest

HERE = Path(__file__).resolve().parent


def module():
    path = HERE / "collect_diagnostic_typing_v2.py"
    spec = importlib.util.spec_from_file_location("typing_v2", path)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def install_review(subject, tmp_path):
    review = tmp_path / "typing-v2-independent-review-v1.json"
    review.write_text(
        json.dumps(
            {
                "schema": subject.REVIEW_SCHEMA,
                "verdict": subject.REVIEW_VERDICT,
                "approved": True,
                "files": {
                    subject.SELF.name: subject._binding(
                        subject.SELF, subject.SELF.read_bytes()
                    ),
                    subject.TEST.name: subject._binding(
                        subject.TEST, subject.TEST.read_bytes()
                    ),
                },
            },
            sort_keys=True,
        )
    )
    subject.REVIEW = review
    return review


def test_frozen_original_and_failure_evidence_are_exact(tmp_path):
    subject = module()
    review = install_review(subject, tmp_path)
    original, identities, provenance = subject._load_original()
    assert (
        hashlib.sha256(subject.ORIGINAL.read_bytes()).hexdigest()
        == subject.ORIGINAL_SHA256
    )
    assert original.__file__ == str(subject.ORIGINAL)
    assert set(identities) == {
        subject.ORIGINAL,
        *(subject.FAILED / name for name in subject.FAILURE_BINDINGS),
        subject.SELF,
        subject.TEST,
        review,
    }
    assert (
        provenance["wrapper"]["sha256"]
        == hashlib.sha256(subject.SELF.read_bytes()).hexdigest()
    )


def test_remote_derivation_adds_only_typing_shim_and_keeps_system_python_command():
    subject = module()
    source = subject.ORIGINAL.read_text()
    provenance = {"wrapper": {"sha256": "a" * 64}}
    derived = subject._typing_remote_source(source, provenance)
    assert derived.count("typing.Never = typing.NoReturn") == 1
    assert derived.count("    remote_main()\n") == 1
    assert repr(provenance) in derived
    assert '["python3", "-c", remote' in source
    compile(derived, "typing-v2-remote.py", "exec")


def test_local_shim_is_annotations_only(monkeypatch):
    subject = module()
    monkeypatch.delattr(typing, "Never", raising=False)
    subject._install_local_shim()
    assert typing.Never is typing.NoReturn


def test_local_shim_preserves_native_never(monkeypatch):
    subject = module()
    sentinel = object()
    monkeypatch.setattr(typing, "Never", sentinel)
    subject._install_local_shim()
    assert typing.Never is sentinel


def test_actual_frozen_main_binds_derived_script_in_claim_and_closure(
    tmp_path, monkeypatch
):
    subject = module()
    install_review(subject, tmp_path)
    fixture_path = HERE / "test_collect_diagnostic.py"
    spec = importlib.util.spec_from_file_location("collector_fixture", fixture_path)
    assert spec and spec.loader
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    _, config, response = fixture.local_context(tmp_path)
    _, _, provenance = subject._load_original()
    derived_sha = hashlib.sha256(
        subject._typing_remote_source(subject.ORIGINAL.read_text(), provenance).encode()
    ).hexdigest()
    response["remote_script_sha256"] = derived_sha
    response["closure"]["remote_script_sha256"] = derived_sha
    response["closure"]["typing_v2"] = provenance
    completed = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout=json.dumps(response, sort_keys=True).encode(),
        stderr=b"",
    )
    real_load = subject._load_original

    def patched_load():
        return real_load()

    monkeypatch.setattr(subject, "_load_original", patched_load)
    monkeypatch.setattr(subject, "REAL_RUN", lambda *_a, **_k: completed)
    output = tmp_path / subject.OUTPUT_NAME
    subject.run(config, output, recover_from_raw=False)
    claim = json.loads((output / "collector-claim-v1.json").read_text())
    closure = json.loads(
        (output / "retrieved-diagnostic-v1/physical-closure.json").read_text()
    )
    assert claim["remote_script_sha256"] == derived_sha
    assert closure["remote_script_sha256"] == derived_sha
    assert claim["collector_sha256"] == subject.ORIGINAL_SHA256
    assert claim["typing_v2"] == provenance
    assert closure["typing_v2"] == provenance


def test_runtime_command_substitution_is_exact(monkeypatch):
    subject = module()
    calls = []
    expected = object()
    monkeypatch.setattr(
        subject,
        "REAL_RUN",
        lambda *args, **kwargs: calls.append((args, kwargs)) or expected,
    )
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "ubuntu@192.222.58.253",
        "python3 -c script config collector remote",
    ]
    assert subject._runtime_run(command, timeout=180) is expected
    sent = calls[0][0][0]
    assert sent[:-1] == command[:-1]
    assert sent[-1] == (
        "/home/ubuntu/model-mesh-20260926/runtime/bin/python -c script config collector remote"
    )
    assert calls[0][1] == {"timeout": 180}


@pytest.mark.parametrize("recover", [False, True])
def test_wrapper_invokes_frozen_main_without_recursion_or_namespace_drift(
    tmp_path, monkeypatch, recover
):
    subject = module()
    calls = []
    fake = types.SimpleNamespace()

    def original_main():
        calls.append(list(sys.argv))

    fake.main = original_main
    fake._remote_source = None
    fake._claim_raw = lambda *_a, **_k: b"{}"
    fake._validate_claim = lambda *_a, **_k: None
    fake._decode_response = lambda *_a, **_k: None
    fake.publish_tree = lambda *_a, **_k: None
    fake.subprocess = types.SimpleNamespace(run=object())
    identities = {tmp_path / "lineage": (1, 2, 3, 4)}
    monkeypatch.setattr(subject, "_load_original", lambda: (fake, identities, {}))
    monkeypatch.setattr(
        subject, "_revalidate", lambda path, expected: calls.append((path, expected))
    )
    protocol = tmp_path / "protocol.json"
    protocol.write_text("{}")
    output = tmp_path / subject.OUTPUT_NAME
    subject.run(protocol, output, recover_from_raw=recover)
    argv = calls[0]
    assert argv[1:] == [
        "--protocol",
        str(protocol),
        "--output",
        str(output),
        *(["--recover-from-raw"] if recover else []),
    ]
    assert callable(fake._remote_source)
    assert calls[1] == (tmp_path / "lineage", (1, 2, 3, 4))


def test_lineage_replacement_stops_before_canonical_publication(tmp_path, monkeypatch):
    subject = module()
    install_review(subject, tmp_path)
    spec = importlib.util.spec_from_file_location(
        "collector_fixture_replacement", HERE / "test_collect_diagnostic.py"
    )
    assert spec and spec.loader
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    _, config, response = fixture.local_context(tmp_path)
    _, _, provenance = subject._load_original()
    derived_sha = hashlib.sha256(
        subject._typing_remote_source(subject.ORIGINAL.read_text(), provenance).encode()
    ).hexdigest()
    response["remote_script_sha256"] = derived_sha
    response["closure"]["remote_script_sha256"] = derived_sha
    response["closure"]["typing_v2"] = provenance
    completed = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout=json.dumps(response, sort_keys=True).encode(),
        stderr=b"",
    )
    monkeypatch.setattr(subject, "REAL_RUN", lambda *_a, **_k: completed)
    original_revalidate = subject._revalidate

    def fail_at_publication(path, expected):
        if path == subject.SELF:
            raise RuntimeError("verified compatibility lineage changed")
        original_revalidate(path, expected)

    monkeypatch.setattr(subject, "_revalidate", fail_at_publication)
    output = tmp_path / subject.OUTPUT_NAME
    with pytest.raises(RuntimeError, match="lineage changed"):
        subject.run(config, output, recover_from_raw=False)
    assert (output / "raw.stdout").exists()
    assert not (output / "retrieved-diagnostic-v1").exists()


def test_wrong_output_namespace_fails_before_loading(monkeypatch, tmp_path):
    subject = module()
    monkeypatch.setattr(
        subject, "_load_original", lambda: pytest.fail("loaded original")
    )
    with pytest.raises(ValueError, match="namespace"):
        subject.run(
            tmp_path / "protocol.json", tmp_path / "wrong", recover_from_raw=False
        )
