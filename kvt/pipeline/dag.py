"""DAG build from a PipelineConfig: per job scorer_env -> answers / traces || stats -> fit -> eval screen -> score ->
plot -> eval full -> score -> plot; natives and controls independent; shared outputs collapse into one node;
capabilities / backends / eval ids checked on CPU (``kvt run --plan``). Owner: agent J (phase 2). STUB."""

from __future__ import annotations

from dataclasses import dataclass

from kvt.config.schema import PipelineConfig
from kvt.pipeline.base import Step, StepKey

_OWNER = "agent J: kvt/pipeline/dag.py"


@dataclass
class Dag:
    steps: dict[StepKey, Step]

    def ready(self, done: frozenset[StepKey]) -> list[StepKey]:
        raise NotImplementedError(_OWNER)


def build_dag(p: PipelineConfig) -> Dag:
    raise NotImplementedError(_OWNER)
