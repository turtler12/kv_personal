"""Gate phase A (kvt venv, GLM-5.3 + source on the GPUs): ``export`` writes, for a few items of a mapped eval step, the
mapped cache (``map/``) and GLM-5.3's own HF prefill of the same prefix (``native/``) with their request lines;
``logprobs`` computes kvt's teacher-forced next-token log-probs (PaddedEngine.next_logprobs) on both caches for the
tokens in ``forced.json`` (fp16, full vocab) -> ``kvt_<arm>.pt``. Commands: kvt_vllm/gates/README.md."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt.config.schema import BackendId  # noqa: E402


class GatePrep:
    """A Generator that never generates: ``export`` dumps both caches per request, ``logprobs`` scores forced
    tokens; ``items`` limits it to those item ids."""

    backend = BackendId(kind="hf")

    def __init__(self, mode: str, out: Path, receiver: Any, items: set[str],
                 forced: dict[str, list[int]] | None = None, steps: int = 256) -> None:
        self.mode, self.out, self.receiver, self.items = mode, out, receiver, items
        self.forced, self.steps = forced, steps

    def _native(self, r: Any) -> Any:
        from kvt.evals.arms import NativePrefix

        return replace(r, prefix=NativePrefix(key="native|" + r.prefix.key, ids=tuple(r.prompt_ids[:r.prefix.length])))

    def run(self, reqs: Any, sink: Any, *, done: frozenset[str]) -> None:
        mine = [r for r in reqs if r.row_id.split("|")[0].split(":")[-1] in self.items and r.row_id.endswith("|first")]
        if self.mode == "export":
            from kvt.gen.vllm_slots import ExportGenerator

            ExportGenerator(self.out / "map", self.receiver).run(mine, sink, done=frozenset())
            ExportGenerator(self.out / "native", self.receiver).run([self._native(r) for r in mine], sink,
                                                                     done=frozenset())
            return
        from kvt.engine.padded import PaddedEngine

        assert self.forced is not None
        eng = PaddedEngine(self.receiver, loop=None, served={})
        vocab = int(self.receiver.model.get_output_embeddings().weight.shape[0])
        every = list(range(vocab))
        for arm, conv in (("map", lambda r: r), ("native", self._native)):
            got: dict[str, list[torch.Tensor]] = {}
            qs = []
            for r in mine:
                f = self.forced.get(r.row_id)
                if f is None:
                    continue
                base = conv(r)
                k = min(self.steps, len(f))
                got[r.row_id] = [None] * k   # type: ignore[list-item]
                qs += [replace(base, row_id=f"{r.row_id}#{j}", prompt_ids=tuple(base.prompt_ids) + tuple(f[:j]))
                       for j in range(k)]

            def keep(q: Any, logp: torch.Tensor) -> None:
                rid, j = q.row_id.rsplit("#", 1)
                got[rid][int(j)] = logp.to(torch.float16)

            eng.next_logprobs(qs, lambda q: every, keep)
            torch.save({rid: torch.stack(v) for rid, v in got.items()}, self.out / f"kvt_{arm}.pt")
            print(f"kvt {arm}: {len(got)} rows x {self.steps} steps -> {self.out / f'kvt_{arm}.pt'}", flush=True)

    def close(self) -> None:
        return None


def main(argv: list[str] | None = None) -> int:
    from kvt.dist import tp
    from kvt.evals.run import EvalWork, load_arm, run_works
    from kvt.gen.vllm_slots import _body
    from kvt.pipeline.ledger import Ledger
    from kvt.pipeline.runner import step_context
    from kvt.pipeline.steps import local_devices

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("export", "logprobs"))
    ap.add_argument("--pipeline", type=Path, required=True)
    ap.add_argument("--step", required=True, help="a mapped GLM-5.3 eval step key")
    ap.add_argument("--items", required=True, help="comma-separated item ids (3-5, one >= 128k tokens)")
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=256)
    a = ap.parse_args(argv)
    p, node, body = _body(a.pipeline, a.step)
    arm = body.arm()
    if arm is None or arm.kind != "mapped":
        raise SystemExit(f"{a.step}: needs a mapped arm with a fitted map")
    items = set(a.items.split(","))
    rules, speed = body.ctx.rules, step_context(node, p.ctx, Ledger(), log_fn=print).speed
    loaded = load_arm(body.spec, arm, body.pair, models=body.models(), speed=speed, rules=rules,
                      devices=local_devices())
    if loaded.generator is not None:
        loaded.generator.close()
    forced = None
    if a.mode == "logprobs":
        forced = {k: list(v) for k, v in json.loads((a.dir / "forced.json").read_text()).items()}
    loaded.generator = GatePrep(a.mode, a.dir, loaded.decoder, items, forced, a.steps)   # type: ignore[assignment]
    wanted = tuple(it.id for it in body.wanted() if it.id in items)
    if set(wanted) != items:
        raise SystemExit(f"items not in this step: {sorted(items - set(wanted))}")
    a.dir.mkdir(parents=True, exist_ok=True)
    root = a.dir / "results"   # rows are never written here (nothing generates); a scratch result root
    run_works([EvalWork(body.spec, body.items, body.n, ids=wanted)], arm, loaded, models=body.models(), speed=speed,
              rules=rules, root=lambda rel: root / rel)
    if tp.is_main:
        print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
