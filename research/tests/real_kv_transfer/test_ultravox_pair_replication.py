from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from router.research.real_kv_transfer.ultravox_pairs import (
    CAPTURE_FORMAT,
    GEOMETRY_1B,
    GEOMETRY_8B,
    PAIR_A_COMPLETE_ENV,
    PAIR_B_ENABLE_ENV,
    PAIR_B_REMAINING_MINUTES_ENV,
    PAIR_V03,
    PAIR_V05,
    capture_metadata,
    default_capture_root,
    default_model_path,
    select_pair,
    tokenizer_fingerprint,
    validate_cache_tensor_geometry,
    validate_capture_metadata,
    validate_local_model_pin,
    validate_runtime_geometry,
    write_local_pin_manifest,
)


def pair_b_environment(minutes: str = "180") -> dict[str, str]:
    return {
        PAIR_B_ENABLE_ENV: "1",
        PAIR_A_COMPLETE_ENV: "1",
        PAIR_B_REMAINING_MINUTES_ENV: minutes,
    }


def test_pair_a_is_unchanged_default_and_paths_are_historical(tmp_path: Path) -> None:
    pair = select_pair(environ={})

    assert pair is PAIR_V05
    assert pair.source.model_id == "fixie-ai/ultravox-v0_5-llama-3_1-8b"
    assert pair.target.revision == "b95bec8ab291eeb04b5cd600dd473377f6b79026"
    assert pair.source.geometry == GEOMETRY_8B
    assert pair.target.geometry == GEOMETRY_1B
    assert default_model_path(pair, "source", tmp_path) == tmp_path / "patched-8b"
    assert default_model_path(pair, "target", tmp_path) == tmp_path / "patched-1b"
    assert default_capture_root(pair, "source", tmp_path) == tmp_path / "target-8b-openbookqa-dev"


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        ({}, PAIR_B_ENABLE_ENV),
        ({PAIR_B_ENABLE_ENV: "1"}, PAIR_A_COMPLETE_ENV),
        (
            {PAIR_B_ENABLE_ENV: "1", PAIR_A_COMPLETE_ENV: "1"},
            PAIR_B_REMAINING_MINUTES_ENV,
        ),
        (pair_b_environment("179"), "at least 180"),
    ],
)
def test_pair_b_fails_closed_until_all_campaign_gates_pass(
    environment: dict[str, str], message: str
) -> None:
    with pytest.raises(RuntimeError, match=message):
        select_pair("v03", environ=environment)


def test_pair_b_exact_pins_and_geometry_are_registered() -> None:
    pair = select_pair("v03", environ=pair_b_environment())

    assert pair is PAIR_V03
    assert pair.source.pin == (
        "fixie-ai/ultravox-v0_3@7c5f93965ed2174c853e253c415ddecedef87cc6"
    )
    assert pair.target.pin == (
        "fixie-ai/ultravox-v0_3-llama-3_2-1b@"
        "48a127493886df1e54c17d612650ae383a6357f6"
    )
    assert pair.source.backbone_revision == "0e9e39f249a16976918f6564b8830bc894c89659"
    assert pair.target.backbone_revision == "9213176726f574b556790deb65791e0c5aa438b6"
    assert pair.source.geometry == GEOMETRY_8B
    assert pair.target.geometry == GEOMETRY_1B


def test_local_patched_target_requires_exact_manifest_snapshots_and_tokenizer(
    tmp_path: Path,
) -> None:
    pin = PAIR_V03.target
    wrapper = tmp_path / pin.revision
    backbone = tmp_path / pin.backbone_revision
    prepared = tmp_path / "patched-1b"
    for directory in (wrapper, backbone, prepared):
        directory.mkdir()
    (wrapper / "tokenizer.json").write_text("pinned-tokenizer")
    (prepared / "tokenizer.json").write_text("pinned-tokenizer")
    (prepared / "config.json").write_text(
        json.dumps({"text_model_id": str(backbone.resolve())})
    )

    manifest = write_local_pin_manifest(
        prepared,
        pin,
        wrapper_snapshot=wrapper,
        backbone_snapshot=backbone,
    )
    assert validate_local_model_pin(prepared, pin) == json.loads(manifest.read_text())

    (prepared / "tokenizer.json").write_text("drifted")
    with pytest.raises(ValueError, match="tokenizer.json differs"):
        validate_local_model_pin(prepared, pin)


def test_direct_integrated_source_must_be_exact_snapshot_with_basic_files(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / PAIR_V03.source.revision
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    (snapshot / "tokenizer.json").write_text("{}")

    payload = validate_local_model_pin(snapshot, PAIR_V03.source)
    assert payload["revision"] == PAIR_V03.source.revision

    (snapshot / "config.json").unlink()
    with pytest.raises(FileNotFoundError, match="config.json"):
        validate_local_model_pin(snapshot, PAIR_V03.source)


class FakeTokenizer:
    bos_token_id = 128000
    eos_token_id = 128009
    pad_token_id = 128009

    def get_vocab(self) -> dict[str, int]:
        return {"A": 32, "B": 33, "<|audio|>": 128256}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.get_vocab().get(token, -1)


def fake_model(geometry=GEOMETRY_1B):
    language_config = SimpleNamespace(
        num_hidden_layers=geometry.layers,
        num_attention_heads=geometry.attention_heads,
        num_key_value_heads=geometry.kv_heads,
        hidden_size=geometry.hidden_size,
        head_dim=geometry.head_dim,
        vocab_size=geometry.base_vocab_size,
    )
    return SimpleNamespace(
        language_model=SimpleNamespace(config=language_config),
        config=SimpleNamespace(audio_token_index=geometry.audio_token_id),
    )


def test_runtime_geometry_and_tokenizer_fingerprint_fail_closed() -> None:
    tokenizer = FakeTokenizer()
    digest = validate_runtime_geometry(fake_model(), tokenizer, PAIR_V03.target)
    assert digest == tokenizer_fingerprint(tokenizer)

    wrong = fake_model()
    wrong.language_model.config.num_hidden_layers = 15
    with pytest.raises(ValueError, match="runtime geometry"):
        validate_runtime_geometry(wrong, tokenizer, PAIR_V03.target)


def test_capture_metadata_is_pair_specific_and_legacy_only_for_v05() -> None:
    metadata = capture_metadata(PAIR_V03, PAIR_V03.source, "abc")
    assert metadata["format_version"] == CAPTURE_FORMAT
    assert validate_capture_metadata(metadata, PAIR_V03, "source") == "abc"

    drifted = dict(metadata, model_revision="main")
    with pytest.raises(ValueError, match="model_revision"):
        validate_capture_metadata(drifted, PAIR_V03, "source")

    legacy = {
        "target_model": PAIR_V05.source.model_id,
        "target_revision": PAIR_V05.source.revision,
        "key_space": "content_pre_rope",
    }
    assert validate_capture_metadata(legacy, PAIR_V05, "source") is None
    with pytest.raises(ValueError, match=CAPTURE_FORMAT):
        validate_capture_metadata(legacy, PAIR_V03, "source")


def test_cache_tensor_geometry_rejects_wrong_head_width() -> None:
    keys = torch.zeros(16, 1, 8, 3, 64)
    validate_cache_tensor_geometry(keys, keys.clone(), PAIR_V03.target)

    wrong = torch.zeros(16, 1, 8, 3, 128)
    with pytest.raises(ValueError, match="does not match"):
        validate_cache_tensor_geometry(wrong, wrong.clone(), PAIR_V03.target)


def test_pipeline_scripts_use_shared_pair_checks() -> None:
    root = Path(__file__).parents[2] / "kv-transfer" / "ultravox_audio"
    capture_source = (root / "capture_ultravox_8b.py").read_text()
    capture_target = (root / "capture_ultravox_1b.py").read_text()
    ridge = (root / "fit_evaluate_ultravox_8b_to_1b_ridge.py").read_text()
    residual = (root / "train_ultravox_8b_to_1b_residual.py").read_text()

    for source in (capture_source, capture_target, ridge):
        assert "PAIR = select_pair()" in source
        assert "validate_local_model_pin" in source
        assert "validate_runtime_geometry" in source
    assert "validate_capture_metadata" in ridge
    assert 'parser.add_argument("--pair"' in residual
    assert "mapper_geometry(artifact, pair)" in residual
