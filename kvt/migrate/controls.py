"""Legacy control checkpoints -> ``controls/<pair>/<control_key>/{weights.safetensors, record.json}`` (SCHEMAS.md
section 8), written with the controls module's own writer (``kvt.controls.finetune.save_control``) so digests and
structure are the ones the eval arm checks.

* **A+LoRA** (old ``reason_sft --task``: ``<name>.lora.safetensors`` with ``<module>.A`` [in, r] / ``<module>.B``
  [r, out] + ``<name>.lora.json``): tensors renamed ``lora.<module>.A`` / ``.B`` and kept as stored (fp32, unmerged;
  scale alpha / rank). A fit whose early stopping selected step 0 (``"selected_step_0": "A"``, no safetensors) is
  migrated as a checkpoint without tensors (``selected_step = 0``: the arm equals the source native).
* **A+FT** (old ``sft_small``: ``<name>/model.safetensors`` = the bf16 weights with any LoRA MERGED in, tied
  ``lm_head`` left out, + ``sft.json``): kind ``full``, the stored bf16 tensors under their HF names. A ``mode = "lora"``
  control trained by the old code therefore comes back as full weights (noted in the record); every configured
  1013 / 1015 FT control is ``mode = "full"``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from kvt.config.keys import plain
from kvt.config.schema import LoraKLControl, ModelSpec, SftControl
from kvt.controls.finetune import LORA_PREFIX, RECORD, RECORD_FORMAT, save_control
from kvt.store.atomic import load_safetensors, read_json, write_json_atomic

CONVERTER = "kvt.migrate.controls"


class ControlMigrationError(ValueError):
    """A legacy checkpoint does not match its control config."""


def lora_paths(root: Path, name: str) -> tuple[Path, Path]:
    """(``<name>.lora.safetensors``, ``<name>.lora.json``) in an old reasoning-mapper root."""
    st = Path(root) / f"{name}.lora.safetensors"
    return st, st.with_suffix(".json")


def convert_lora(cfg: LoraKLControl, *, weights: Path | None, record: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """(new tensors, legacy record) of an old A+LoRA fit; checks rank / alpha / targets against ``cfg``."""
    rec = read_json(record)
    if not isinstance(rec, dict):
        raise ControlMigrationError(f"{record}: not a LoRA record")
    args = rec.get("args") or {}
    if int(args.get("rank", -1)) != cfg.rank or float(args.get("alpha", -1.0)) != cfg.alpha:
        raise ControlMigrationError(f"{record}: rank {args.get('rank')} / alpha {args.get('alpha')} != control "
                                    f"rank {cfg.rank} / alpha {cfg.alpha}")
    if rec.get("selected_step_0") == "A":
        return {}, rec
    if weights is None or not Path(weights).exists():
        raise ControlMigrationError(f"{record}: no LoRA weights although step 0 was not selected")
    tensors, _ = load_safetensors(Path(weights))
    out: dict[str, torch.Tensor] = {}
    for name, t in tensors.items():
        module, _, ab = name.rpartition(".")
        if ab not in ("A", "B") or module.rsplit(".", 1)[-1] not in cfg.targets:
            raise ControlMigrationError(f"{weights}: tensor {name} is not a LoRA factor of {cfg.targets}")
        out[f"{LORA_PREFIX}{module}.{ab}"] = t
    for name, t in out.items():
        if name.endswith(".A") and int(t.shape[1]) != cfg.rank:
            raise ControlMigrationError(f"{weights}: {name} has rank {t.shape[1]}, the control {cfg.rank}")
    return out, rec


def convert_sft(cfg: SftControl, *, ckpt_dir: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any], list[str]]:
    """(new tensors, legacy record, notes) of an old sft_small checkpoint directory."""
    rec = read_json(Path(ckpt_dir) / "sft.json")
    if not isinstance(rec, dict):
        raise ControlMigrationError(f"{ckpt_dir}/sft.json: not an sft record")
    tensors, _ = load_safetensors(Path(ckpt_dir) / "model.safetensors")
    notes = []
    if cfg.mode == "lora":
        notes.append("old sft_small saved LoRA checkpoints merged into bf16 weights: stored as kind 'full'")
    bad = [k for k, t in tensors.items() if t.dtype != torch.bfloat16]
    if bad:
        raise ControlMigrationError(f"{ckpt_dir}: non-bf16 tensors {bad[:3]}")
    return dict(tensors), rec, notes


def write_control(out_dir: Path, *, cfg: LoraKLControl | SftControl, tensors: Mapping[str, torch.Tensor],
                  control_key: str, pair: str, name: str, source: ModelSpec, receiver: ModelSpec, data_key: str,
                  legacy_path: str, legacy_record: Mapping[str, Any], notes: Sequence[str]) -> str:
    """Write weights + record; returns the digest."""
    if isinstance(cfg, LoraKLControl):
        digest = save_control(out_dir, "lora", rank=cfg.rank, alpha=cfg.alpha, targets=cfg.targets, tensors=tensors)
        curve = legacy_record.get("es_curve")
        fields: dict[str, object] = {"selected_step": int(legacy_record.get("es_best_step") or 0) if tensors else 0,
                                     "curve": json.loads(curve) if isinstance(curve, str) else plain(curve)}
    else:
        digest = save_control(out_dir, "full", rank=0, alpha=0.0, targets=(), tensors=tensors)
        fields = {"epochs": cfg.checkpoint_epoch, "curve": plain(legacy_record.get("curve")),
                  "dropped": plain(legacy_record.get("dropped") or legacy_record.get("dropped_ids"))}
    rec = {"format": RECORD_FORMAT, "control_key": control_key, "digest": digest, "pair": pair, "name": name,
           "control": plain(cfg), "model": source.identity(), "receiver": receiver.identity(), "data_key": data_key,
           **fields,
           "provenance": {"gpu": legacy_record.get("gpu"), "gpus": None, "tf": None, "torch": None,
                          "host": None, "started": None, "finished": legacy_record.get("saved")},
           "migrated_from": {"path": legacy_path, "legacy_digest": legacy_record.get("digest")
                             or legacy_record.get("lora_sha256"), "converter": CONVERTER,
                             "legacy_record": plain(_small(legacy_record)), "notes": list(notes)}}
    write_json_atomic(Path(out_dir) / RECORD, rec)
    return digest


def _small(rec: Mapping[str, Any]) -> dict[str, Any]:
    """The legacy record without bulky per-item lists (kept in the legacy file)."""
    return {k: v for k, v in rec.items() if not (isinstance(v, list) and len(v) > 64)}
