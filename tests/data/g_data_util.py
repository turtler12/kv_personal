"""Helpers shared by tests/data (a uniquely named module: test dirs share sys.path)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from kvt.config.load import load_globals

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "G-data"
HF_HOME = Path.home() / ".cache" / "huggingface"
RAW = HF_HOME / "kvt-raw"
RULES = load_globals()
SELECTION = {"namespace": RULES.docs.namespace, "dataset_name": "kvt-domain/generic-mix-v1", "split": "train"}
POOL_PROV = {"selection": SELECTION}
PROMPT_PROV = {"context_cap": 7500, "max_prompt": 8192, "count_tokenizer": {"cut": "t@r"},
               "derived_from": {"file": "f.jsonl", "sha256": "0"}, "rules": {"rows": "fixture"}}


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


def write_pin(hot: Path, pin: str, rows: Sequence[Mapping[str, object]], *, provenance: Mapping[str, object] | None,
              file: str | None = None) -> Path:
    """A data pin ``<hot>/data/<pin>/{<file or pin.jsonl>, MANIFEST.json}`` holding ``rows``."""
    root = hot / "data" / pin
    root.mkdir(parents=True, exist_ok=True)
    file = file or f"{pin}.jsonl"
    payload = "".join(json.dumps(dict(r), ensure_ascii=False) + "\n" for r in rows).encode()
    (root / file).write_bytes(payload)
    man: dict[str, object] = {"pin": pin, "files": [{"path": file, "size": len(payload),
                                                     "sha256": hashlib.sha256(payload).hexdigest()}],
                              "source": "tests/data fixture", "created": "2026-10-19T00:00:00Z"}
    if provenance is not None:
        man["provenance"] = dict(provenance)
    (root / "MANIFEST.json").write_text(json.dumps(man))
    return root


def write_prompt_set(hot: Path, cfg_root: Path, name: str, rows: Sequence[Mapping[str, object]],
                     count_tokenizer: Mapping[str, str] | None = None) -> None:
    """A prompt set from old-format rows ``{id, family, thinking, context, instruction}``: ``<cfg_root>/prompts/
    <name>.toml`` (one ``{q}`` template per family, ``""`` for families without instructions) + its contexts pin
    (context right-stripped, as the old builder stored it; fill ``q`` = the row's instruction). ``count_tokenizer``
    (default ``{cut = "t@r"}``) is written to both provenance blocks (e.g. with the receiver's ``fingerprint``, which
    the data-tokenizer guard compares)."""
    ct = dict(count_tokenizer or PROMPT_PROV["count_tokenizer"])   # type: ignore[arg-type]
    fams: dict[str, bool] = {}
    for r in rows:
        fams[str(r["family"])] = bool(r["thinking"])
    has = {f: any(r["instruction"] for r in rows if r["family"] == f) for f in fams}
    lines = [f'contexts = {{ pin = "{name}", file = "contexts.jsonl" }}',
             'assign = { rule = "sha256_mod", salt = "s", tag = "t", missing_fill = "first" }',
             'assemble = { template = "{context}\\n\\n{instruction}", empty_instruction = "{context}" }']
    for f, think in fams.items():
        text = "{q}" if has[f] else ""
        lines += [f"[families.{f}]", f"thinking = {str(think).lower()}",
                  f'templates = [{{ name = "x", text = "{text}" }}]']
    ct_toml = "{ " + ", ".join(f'{k} = "{v}"' for k, v in ct.items()) + " }"
    lines += ["[provenance]", 'context_cap = 7500', 'max_prompt = 8192', f"count_tokenizer = {ct_toml}",
              'derived_from = { file = "f.jsonl", sha256 = "0" }', "[provenance.rules]", 'rows = "fixture"']
    (cfg_root / "prompts").mkdir(parents=True, exist_ok=True)
    (cfg_root / "prompts" / f"{name}.toml").write_text("\n".join(lines) + "\n")
    ctx = [{"id": r["id"], "family": r["family"], "context": str(r["context"]).rstrip(),
            "fill": {"q": r["instruction"]} if r["instruction"] else {}} for r in rows]
    write_pin(hot, name, ctx, provenance={**PROMPT_PROV, "count_tokenizer": ct}, file="contexts.jsonl")


class CountingTok:
    """Wraps a tokenizer and counts ``encode`` calls (token-cache checks)."""

    def __init__(self, tok) -> None:  # noqa: ANN001
        self.tok, self.calls = tok, 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        self.calls += 1
        return self.tok.encode(text, add_special_tokens=add_special_tokens)

    def __getattr__(self, name: str):  # noqa: ANN204
        return getattr(self.tok, name)
