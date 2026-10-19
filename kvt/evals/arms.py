"""Arm resolution (pair arms grammar -> ArmId) and prefix construction per arm kind (adapter-generic
PrefixProviders: native, qonly, mapped at ``map_dtype``, control). Owner: agent H. STUB."""

from __future__ import annotations

from collections.abc import Mapping

from kvt.config.schema import EvalSpec, PairConfig
from kvt.evals.base import ArmId
from kvt.maps.artifact import SlotMap
from kvt.models.base import ModelAdapter, PrefixProvider

_OWNER = "agent H: kvt/evals/arms.py"


def resolve_arms(pair: PairConfig, spec: EvalSpec, *, map_digests: Mapping[str, str],
                 control_digests: Mapping[str, str]) -> tuple[ArmId, ...]:
    raise NotImplementedError(_OWNER)


def prefix_provider(arm: ArmId, key: str, ids: tuple[int, ...], *, source: ModelAdapter | None,
                    slot_map: SlotMap | None, spec: EvalSpec) -> PrefixProvider:
    raise NotImplementedError(_OWNER)
