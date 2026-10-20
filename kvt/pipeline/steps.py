"""Step kinds (``STEP_KINDS``: what each kind does, its outputs, ``done()`` and resume unit, and its body factory) and
``kvt step <key> --pipeline P``, the one way to run a DAG node (the runner's subprocess, or by hand).

A body factory ``(node, ctx) -> StepBody`` reads the node's ``spec.args`` (plain JSON) and the plan context. Bodies are
registered with :func:`register_body`; a kind without one cannot run (``kvt run`` refuses it before claiming the
WRITER). The ``weights`` body lives here; the other bodies are wired in phase 3 (integration).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from kvt.config.schema import ModelSpec
    from kvt.pipeline.base import StepContext
    from kvt.pipeline.dag import Node, PlanContext


class NoStepBody(NotImplementedError):
    """No body factory is registered for a step kind."""


class StepBody(Protocol):
    """The work of one node (``kvt.pipeline.base.Step`` minus the DAG fields)."""

    def outputs(self) -> tuple[str, ...]: ...

    def inputs(self) -> tuple[str, ...]: ...

    def resume_rels(self) -> tuple[str, ...]: ...

    def result_key(self) -> str | None: ...

    def done(self) -> bool: ...

    def run(self, ctx: StepContext) -> None: ...


BodyFactory = Callable[["Node", "PlanContext"], StepBody]


@dataclass
class StepKindInfo:
    """``doc`` = what the kind does / writes / when it is done / what it resumes from (``kvt list steps``)."""

    doc: str
    body: BodyFactory | None = None


STEP_KINDS: dict[str, StepKindInfo] = {
    "weights": StepKindInfo("pinned weights + tokenizer of one model into its own HF cache (hot only); done = the "
                            "snapshot is cached"),
    "scorer_env": StepKindInfo("one harness scorer's environment (_hot/scorer_envs/<scorer>@<version>); done = built"),
    "answers": StepKindInfo("receiver answer set (policy/<receiver>/<answers_key>/); done = rows >= n; resumes per row"),
    "traces": StepKindInfo("receiver traces on a bench's task_train / task_val items (results/<traces eval>/...); "
                           "done = rows >= n; resumes per row"),
    "stats": StepKindInfo("stage-1 moments (stats/<pair>/<stats_key>/); done = record exists; resumes every N docs"),
    "fit": StepKindInfo("one map: stage 1 (+ stage 2) -> maps/<pair>/<run_key>/; done = record exists; resumes at "
                        "every held-out check"),
    "control": StepKindInfo("one A+LoRA / A+FT control -> controls/<pair>/<control_key>/; done = record exists"),
    "native": StepKindInfo("native / qonly arm rows (results/<eval>/native/<model>/); done = rows >= n; per row"),
    "eval": StepKindInfo("mapped / control arm rows (results/<eval>/<mapped|control>/<pair>/); done = rows >= n"),
    "score": StepKindInfo("score file of one result file (<result>.scores/<scorer>.jsonl); done = no pending row "
                          "among the first n"),
    "plot": StepKindInfo("one plot of the pipeline (runs/<p>/plots/<plot>-<phase>.png + .json)"),
    "parity": StepKindInfo("optional local-vs-OpenRouter parity report (reports only, never blocks; paid)"),
}


def register_body(kind: str) -> Callable[[BodyFactory], BodyFactory]:
    """Decorator: register the body factory of a step kind."""
    def deco(fn: BodyFactory) -> BodyFactory:
        info = STEP_KINDS[kind]
        if info.body is not None and info.body is not fn:
            raise ValueError(f"step kind {kind!r} has two body factories")
        info.body = fn
        return fn
    return deco


def missing_bodies(kinds: set[str]) -> list[str]:
    return sorted(k for k in kinds if STEP_KINDS[k].body is None)


# ------------------------------------------------------------------------------------------------- weights
def fetch_weights(spec: ModelSpec, *, local_only: bool = False) -> Path | None:
    """The pinned weight snapshot of ``spec`` in its own HF cache (downloaded unless ``local_only``; then None when
    it is not cached). A download also fetches the pinned tokenizer."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    from kvt import paths
    from kvt.models.fp8_dequant import WEIGHT_PATTERNS

    try:
        snap = snapshot_download(repo_id=spec.hf_id, revision=spec.revision, allow_patterns=list(WEIGHT_PATTERNS),
                                 cache_dir=str(paths.weights_cache(spec.hf_cache)), local_files_only=local_only)
    except LocalEntryNotFoundError:
        return None
    if not local_only:
        from kvt.models.registry import load_tokenizer

        load_tokenizer(spec)
    return Path(snap)


@dataclass
class WeightsBody:
    spec: ModelSpec

    def outputs(self) -> tuple[str, ...]:
        return ()

    def inputs(self) -> tuple[str, ...]:
        return ()

    def resume_rels(self) -> tuple[str, ...]:
        return ()

    def result_key(self) -> str | None:
        return None

    def done(self) -> bool:
        return fetch_weights(self.spec, local_only=True) is not None

    def run(self, ctx: StepContext) -> None:
        ctx.log(f"weights {self.spec.name}: {fetch_weights(self.spec)}")


@register_body("weights")
def _weights(node: Node, ctx: PlanContext) -> StepBody:
    return WeightsBody(ctx.models[str(node.spec.args["model"])])


# ------------------------------------------------------------------------------------------------- kvt step
def run_step(pipeline: Path, key: str, *, from_runner: bool) -> int:
    """``kvt step <key> --pipeline P``: rebuild the plan, find the node (refused when the frozen plan disagrees) and
    run its body with a ledger heartbeat. By hand (not ``from_runner``) the step also claims the WRITER first and
    pushes what it wrote after. Returns the exit code (``kvt.pipeline.runner.OOM_EXIT`` on a CUDA OOM)."""
    from kvt.pipeline.ledger import Ledger, StepHeartbeat
    from kvt.pipeline.runner import OOM_EXIT, planned_node, step_context
    from kvt.store import sync, writer

    node, ctx = planned_node(pipeline, key)
    led = Ledger()
    if not from_runner:
        from kvt import paths

        writer.claim(ctx.pipeline.name, paths.pod_id(), takeover=False)
    with StepHeartbeat(node.key, led, every_s=ctx.rules.runner.heartbeat_s):
        try:
            node.run(step_context(node, ctx, led))
        except Exception as e:
            if type(e).__name__ == "OutOfMemoryError" or "CUDA out of memory" in str(e):
                print(f"{node.key}: out of memory: {e}", flush=True)
                return OOM_EXIT
            raise
    if not from_runner:
        print(f"push: {sync.push([*node.outputs(), *node.resume_rels()])} files")
    return 0
