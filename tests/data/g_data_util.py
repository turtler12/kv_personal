"""Helpers shared by tests/data (a uniquely named module: test dirs share sys.path)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "G-data"
HF_HOME = Path.home() / ".cache" / "huggingface"
RAW = HF_HOME / "kvt-raw"
SELECTION = {"namespace": "qwen3-kv-transfer-v1", "dataset_name": "kvt-domain/generic-mix-v1", "split": "train"}


def golden(name: str) -> object:
    return json.loads((GOLDEN / f"{name}.json").read_text())


def tokenizer(name: str):  # noqa: ANN201
    """The pinned tokenizer of model ``name`` from the local HF hub cache (tokenizer files only), else skip."""
    from huggingface_hub import constants

    from kvt.config.load import load_model
    from kvt.models import registry

    try:
        return registry.load_tokenizer(load_model(name), cache_dir=constants.HF_HUB_CACHE, local_files_only=True)
    except OSError:
        pytest.skip(f"tokenizer files of {name} are not in the local HF cache")


def write_pin(hot: Path, pin: str, rows: Sequence[Mapping[str, object]], *, selection: Mapping[str, str] | None = None
              ) -> Path:
    """A data pin ``<hot>/data/<pin>/{<pin>.jsonl, MANIFEST.json}`` holding ``rows``."""
    root = hot / "data" / pin
    root.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(dict(r), ensure_ascii=False) + "\n" for r in rows).encode()
    (root / f"{pin}.jsonl").write_bytes(payload)
    man: dict[str, object] = {"pin": pin, "files": [{"path": f"{pin}.jsonl", "size": len(payload),
                                                     "sha256": hashlib.sha256(payload).hexdigest()}],
                              "source": "tests/data fixture", "created": "2026-10-19T00:00:00Z"}
    if selection is not None:
        man["selection"] = dict(selection)
    (root / "MANIFEST.json").write_text(json.dumps(man))
    return root


class CountingTok:
    """Wraps a tokenizer and counts ``encode`` calls (token-cache checks)."""

    def __init__(self, tok) -> None:  # noqa: ANN001
        self.tok, self.calls = tok, 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        self.calls += 1
        return self.tok.encode(text, add_special_tokens=add_special_tokens)

    def __getattr__(self, name: str):  # noqa: ANN204
        return getattr(self.tok, name)
