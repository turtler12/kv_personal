from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

import experiments.wasian_cache_transfer as wasian_cache_transfer
from experiments.wasian_cache_transfer.runner import (
    ExperimentConfig,
    build_parser,
    load_prompts_json,
    main,
    read_slot_map_digest,
    receiver_arm_sequence,
    run_experiment,
    tokenize_prompt,
    validate_inputs,
)


def test_package_exports_runner_api_lazily() -> None:
    assert wasian_cache_transfer.ExperimentConfig is ExperimentConfig
    assert wasian_cache_transfer.run_experiment is run_experiment


def _slotmap(path: Path, digest: str = "0123456789abcdef") -> Path:
    metadata = {
        "format": "kvt-slotmap-v1",
        "digest": digest,
        "artifact_json": json.dumps({"layers": []}),
    }
    header = json.dumps({"__metadata__": metadata}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header)
    return path


def _config(tmp_path: Path, *, digest: str = "0123456789abcdef") -> ExperimentConfig:
    configs = tmp_path / "generic" / "configs"
    (configs / "models").mkdir(parents=True)
    (configs.parent / "kvt").mkdir()
    (configs / "models" / "qwen3.5-4b.toml").write_text("name = 'fixture'\n")
    (configs / "models" / "qwen3.8-27b.toml").write_text("name = 'target'\n")
    target = tmp_path / "target"
    target.mkdir()
    (target / "config.json").write_text("{}")
    (target / "model.safetensors").write_bytes(b"weights")
    slot_map = _slotmap(tmp_path / "map.safetensors")
    return ExperimentConfig(
        source_model="qwen3.5-4b",
        config_root=configs,
        target_model=target,
        target_revision="immutable-revision-123",
        slot_map=slot_map,
        expected_digest=digest,
    )


def test_read_slot_map_digest_reads_metadata_without_torch(tmp_path: Path) -> None:
    path = _slotmap(tmp_path / "map.safetensors", "feedfacecafebeef")
    assert read_slot_map_digest(path) == "feedfacecafebeef"


def test_validate_inputs_accepts_complete_local_fixture(tmp_path: Path) -> None:
    result = validate_inputs(_config(tmp_path))
    assert result["slot_map_digest"] == "0123456789abcdef"
    assert len(result["slot_map_sha256"]) == 64


def test_validate_inputs_accepts_pinned_local_source(tmp_path: Path) -> None:
    config = _config(tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}")
    (source / "model.safetensors").write_bytes(b"weights")
    config = ExperimentConfig(
        **{
            **config.__dict__,
            "source_model_path": source,
            "source_revision": "source-revision-123",
        }
    )
    assert validate_inputs(config)["slot_map_digest"] == "0123456789abcdef"


def test_local_source_requires_path_and_revision_together(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config = ExperimentConfig(**{**config.__dict__, "source_model_path": tmp_path / "source"})
    with pytest.raises(ValueError, match="provided together"):
        validate_inputs(config)


def test_digest_mismatch_stops_before_generic_kvt_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(tmp_path, digest="wrong-digest")
    installed = False

    def unexpected_install(_: Path) -> None:
        nonlocal installed
        installed = True

    monkeypatch.setattr("experiments.wasian_cache_transfer.runner._install_generic_kvt", unexpected_install)
    with pytest.raises(ValueError, match="digest"):
        run_experiment(config)
    assert not installed


@pytest.mark.parametrize("missing", ["config", "weights", "map"])
def test_missing_files_fail_in_preflight(tmp_path: Path, missing: str) -> None:
    config = _config(tmp_path)
    if missing == "config":
        (config.target_model / "config.json").unlink()
    elif missing == "weights":
        (config.target_model / "model.safetensors").unlink()
    else:
        config.slot_map.unlink()
    with pytest.raises(ValueError):
        validate_inputs(config)


def test_cli_collects_repeated_prompts_and_separate_devices(tmp_path: Path) -> None:
    args = build_parser().parse_args([
        "--config-root", str(tmp_path / "configs"),
        "--target-model", str(tmp_path / "target"),
        "--target-revision", "revision-123456789",
        "--slot-map", str(tmp_path / "map.safetensors"),
        "--expected-digest", "abc",
        "--source-device", "cuda:2",
        "--receiver-device", "cuda:5",
        "--source-model-path", str(tmp_path / "source"),
        "--source-revision", "source-revision-123",
        "--prompt", "one",
        "--prompt", "two",
        "--prompts-json", str(tmp_path / "prompts.json"),
        "--max-new-tokens", "3",
        "--source-native",
        "--chat-template",
        "--thinking-mode", "off",
        "--receiver-arm-order", "alternate",
    ])
    assert args.prompts == ["one", "two"]
    assert args.prompts_json == tmp_path / "prompts.json"
    assert args.source_device == "cuda:2"
    assert args.receiver_device == "cuda:5"
    assert args.source_model_path == tmp_path / "source"
    assert args.source_revision == "source-revision-123"
    assert args.max_new_tokens == 3
    assert args.source_native is True
    assert args.chat_template is True
    assert args.thinking_mode == "off"
    assert args.receiver_arm_order == "alternate"


def test_new_generation_options_preserve_defaults(tmp_path: Path) -> None:
    args = build_parser().parse_args([
        "--config-root", str(tmp_path / "configs"),
        "--target-model", str(tmp_path / "target"),
        "--target-revision", "revision-123456789",
        "--slot-map", str(tmp_path / "map.safetensors"),
        "--expected-digest", "abc",
    ])
    assert args.source_native is False
    assert args.chat_template is False
    assert args.thinking_mode == "default"
    assert args.receiver_arm_order == "native-first"
    config = ExperimentConfig(
        source_model=args.source_model,
        config_root=args.config_root,
        target_model=args.target_model,
        target_revision=args.target_revision,
        slot_map=args.slot_map,
        expected_digest=args.expected_digest,
    )
    assert config.source_native is False
    assert config.chat_template is False
    assert config.thinking_mode == "default"
    assert config.receiver_arm_order == "native-first"


class _FakeTensor:
    def __init__(self, values: list[list[int]]) -> None:
        self.values = values

    def __getitem__(self, key: tuple[slice, slice]) -> "_FakeTensor":
        rows, columns = key
        return _FakeTensor([row[columns] for row in self.values[rows]])


class _Tokenized:
    def __init__(self, input_ids: _FakeTensor) -> None:
        self.input_ids = input_ids


class _FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def __call__(self, prompt: str, **kwargs: object) -> _Tokenized:
        self.calls.append(("raw", (prompt, kwargs)))
        return _Tokenized(_FakeTensor([[1, 2, 3, 4]]))

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: object) -> _FakeTensor:
        self.calls.append(("chat", (messages, kwargs)))
        return _FakeTensor([[5, 6, 7, 8]])


class _BatchEncodingChatTokenizer(_FakeTokenizer):
    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: object) -> _Tokenized:
        self.calls.append(("chat", (messages, kwargs)))
        return _Tokenized(_FakeTensor([[9, 10, 11, 12]]))


class _NoThinkingChatTokenizer(_FakeTokenizer):
    def apply_chat_template(
        self, messages: list[dict[str, str]], **kwargs: object
    ) -> _FakeTensor:
        self.calls.append(("chat", (messages, dict(kwargs))))
        if "enable_thinking" in kwargs:
            raise TypeError("unexpected keyword argument 'enable_thinking'")
        return _FakeTensor([[13, 14, 15]])


def test_tokenize_prompt_preserves_raw_tokenization() -> None:
    tokenizer = _FakeTokenizer()
    result = tokenize_prompt(tokenizer, "hello", chat_template=False, max_prompt_tokens=3)
    assert result.values == [[1, 2, 3]]
    assert tokenizer.calls == [("raw", ("hello", {"return_tensors": "pt", "add_special_tokens": True}))]


def test_tokenize_prompt_applies_single_user_chat_template() -> None:
    tokenizer = _FakeTokenizer()
    result = tokenize_prompt(tokenizer, "hello", chat_template=True, max_prompt_tokens=3)
    assert result.values == [[5, 6, 7]]
    assert tokenizer.calls == [
        (
            "chat",
            (
                [{"role": "user", "content": "hello"}],
                {"add_generation_prompt": True, "tokenize": True, "return_tensors": "pt"},
            ),
        )
    ]


def test_tokenize_prompt_accepts_chat_template_batch_encoding() -> None:
    tokenizer = _BatchEncodingChatTokenizer()
    result = tokenize_prompt(tokenizer, "hello", chat_template=True, max_prompt_tokens=2)
    assert result.values == [[9, 10]]


@pytest.mark.parametrize(("mode", "expected"), [("on", True), ("off", False)])
def test_tokenize_prompt_controls_chat_thinking(mode: str, expected: bool) -> None:
    tokenizer = _FakeTokenizer()
    result = tokenize_prompt(
        tokenizer,
        "hello",
        chat_template=True,
        max_prompt_tokens=3,
        thinking_mode=mode,
    )
    assert result.values == [[5, 6, 7]]
    assert tokenizer.calls[0][1][1]["enable_thinking"] is expected


def test_tokenize_prompt_retries_when_thinking_keyword_is_rejected() -> None:
    tokenizer = _NoThinkingChatTokenizer()
    result = tokenize_prompt(
        tokenizer,
        "hello",
        chat_template=True,
        max_prompt_tokens=2,
        thinking_mode="off",
    )
    assert result.values == [[13, 14]]
    assert tokenizer.calls[0][1][1]["enable_thinking"] is False
    assert "enable_thinking" not in tokenizer.calls[1][1][1]


def test_load_prompts_json_accepts_strings_and_preserves_object_metadata(tmp_path: Path) -> None:
    path = tmp_path / "prompts.json"
    records = ["plain", {"id": "p-1", "prompt": "structured", "category": "facts"}]
    path.write_text(json.dumps(records))
    assert load_prompts_json(path) == tuple(records)


@pytest.mark.parametrize(
    "payload",
    [[], {}, [{"prompt": "missing id"}], [{"id": "empty", "prompt": ""}], [3]],
)
def test_load_prompts_json_rejects_invalid_payloads(tmp_path: Path, payload: object) -> None:
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="prompt|list"):
        load_prompts_json(path)


def test_main_combines_prompts_json_with_repeated_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "prompts.json"
    record = {"id": "p-1", "prompt": "structured", "language": "en"}
    path.write_text(json.dumps([record]))
    captured: list[ExperimentConfig] = []

    def fake_run(config: ExperimentConfig) -> dict[str, object]:
        captured.append(config)
        return {"results": []}

    monkeypatch.setattr("experiments.wasian_cache_transfer.runner.run_experiment", fake_run)
    assert (
        main(
            [
                "--config-root",
                str(tmp_path / "configs"),
                "--target-model",
                str(tmp_path / "target"),
                "--target-revision",
                "revision-123456789",
                "--slot-map",
                str(tmp_path / "map.safetensors"),
                "--expected-digest",
                "abc",
                "--prompts-json",
                str(path),
                "--prompt",
                "inline",
                "--thinking-mode",
                "off",
            ]
        )
        == 0
    )
    assert captured[0].prompts == (record, "inline")
    assert captured[0].thinking_mode == "off"
    assert json.loads(capsys.readouterr().out) == {"results": []}


@pytest.mark.parametrize(
    ("order", "prompt_index", "expected"),
    [
        ("native-first", 0, ("native", "mapped")),
        ("native-first", 1, ("native", "mapped")),
        ("mapped-first", 0, ("mapped", "native")),
        ("alternate", 0, ("native", "mapped")),
        ("alternate", 1, ("mapped", "native")),
        ("alternate", 2, ("native", "mapped")),
    ],
)
def test_receiver_arm_sequence(
    order: str, prompt_index: int, expected: tuple[str, str]
) -> None:
    assert receiver_arm_sequence(order, prompt_index) == expected


def test_receiver_arm_sequence_rejects_unknown_order() -> None:
    with pytest.raises(ValueError, match="unknown receiver arm order"):
        receiver_arm_sequence("random", 0)


def test_validate_inputs_rejects_unknown_receiver_order(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config = ExperimentConfig(**{**config.__dict__, "receiver_arm_order": "random"})
    with pytest.raises(ValueError, match="unknown receiver arm order"):
        validate_inputs(config)


def test_prompts_v1_is_balanced_and_well_formed() -> None:
    path = Path("experiments/wasian_cache_transfer/prompts_v1.json")
    prompts = json.loads(path.read_text())
    assert len(prompts) == 30
    assert len({item["id"] for item in prompts}) == 30
    assert all(set(item) == {"id", "category", "language", "prompt"} for item in prompts)
    counts: dict[str, int] = {}
    for item in prompts:
        counts[item["category"]] = counts.get(item["category"], 0) + 1
        assert item["prompt"].strip()
    assert counts == {
        "english": 5,
        "chinese": 5,
        "bilingual-cultural": 5,
        "reasoning-code": 5,
        "refusal-political-sensitivity": 4,
        "china-us-political": 6,
    }
