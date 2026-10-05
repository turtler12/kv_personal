"""Model registry: short names -> pinned Qwen3 checkpoints, plus a loader.

All same-family Qwen3 dense models share num_key_value_heads=8 and head_dim=128
(only layer/attention-head counts differ), which is what makes the ridge transfer
geometry valid across every pair here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .modeling import LoadedCheckpoint, PinnedCheckpoint, load_pinned_checkpoint


@dataclass(frozen=True, slots=True)
class DatasetPin:
    dataset_id: str
    name: str | None
    split: str
    revision: str
    text_key: str = "text"
    id_key: str | None = None


# short name -> pinned checkpoint. Revisions are immutable 40-hex commit SHAs.
REGISTRY: dict[str, PinnedCheckpoint] = {
    "0.6B": PinnedCheckpoint(
        "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca",
        expected_layers=28, expected_kv_heads=8, expected_head_dim=128,
    ),
    "1.7B": PinnedCheckpoint(
        "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        expected_layers=28, expected_kv_heads=8, expected_head_dim=128,
    ),
    "4B": PinnedCheckpoint(
        "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c",
        expected_layers=36, expected_kv_heads=8, expected_head_dim=128,
    ),
    "8B": PinnedCheckpoint(
        "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218",
        expected_layers=36, expected_kv_heads=8, expected_head_dim=128,
    ),
    "14B": PinnedCheckpoint(
        "Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18",
        expected_layers=40, expected_kv_heads=8, expected_head_dim=128,
    ),
    "32B": PinnedCheckpoint(
        "Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137",
        expected_layers=64, expected_kv_heads=8, expected_head_dim=128,
    ),
}

# Calibration corpus the ridge mapper is always trained on.
# id_key matches the original config (configs/kv-transfer/*.yaml data.calibration.id_key).
FINEWEB = DatasetPin(
    dataset_id="HuggingFaceFW/fineweb-edu",
    name="sample-10BT",
    split="train",
    revision="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
    text_key="text",
    id_key="id",
)

# WikiText-2 for the LM-metric prompts.
WIKITEXT = DatasetPin(
    dataset_id="Salesforce/wikitext",
    name="wikitext-2-raw-v1",
    split="test",
    revision="b08601e04326c79dfdd32d625aee71d232d685c3",
    text_key="text",
)


def available() -> list[str]:
    return list(REGISTRY)


def resolve(name: str) -> PinnedCheckpoint:
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown model name {name!r}; available: {', '.join(REGISTRY)}"
        ) from None


def load_model(
    name: str,
    *,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    local_files_only: bool = False,
) -> LoadedCheckpoint:
    """Load a registered model pinned to one GPU (not device_map='auto')."""

    return load_pinned_checkpoint(
        resolve(name),
        torch_dtype=dtype,
        device_map={"": device},
        local_files_only=local_files_only,
    )
