"""Forward-only fixed global-bank gains fitted to actual Small output distributions."""

import argparse
import json
import shutil
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import torch

from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm.inkling_compact_timing import Client
from kvt_vllm.inkling_logit_distillation import partition_kl
from kvt_vllm.inkling_map import _tensor_digest
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_receiver_logit_prepare import FORMAT, combine


def update(gains, first, second, gradient, step, rate=0.03):
    first = 0.9 * first + 0.1 * gradient
    second = 0.999 * second + 0.001 * gradient.square()
    value = gains - rate * (first / (1 - 0.9**step)) / ((second / (1 - 0.999**step)).sqrt() + 1e-8)
    return value.clamp(0, 2), first, second


def summarized(records):
    groups = {}
    for r in records:
        key = (r["uid"], r["variant"])
        groups.setdefault(key, []).append(r["kl"])
    result = {}
    for variant in sorted({r["variant"] for r in records}):
        docs = [sum(v) / len(v) for (u, a), v in groups.items() if a == variant]
        rows = [r for r in records if r["variant"] == variant]
        result[variant] = dict(
            documents=len(docs),
            terminals=len(rows),
            document_mean_kl=sum(docs) / len(docs),
            by_kind={
                kind: dict(n=len(values), mean_kl=sum(values) / len(values))
                for kind in ("question", "teacher_forced_answer")
                if (values := [r["kl"] for r in rows if r["kind"] == kind])
            },
        )
    return result


class Experiment:
    def __init__(self, args):
        self.a = args
        self.small = Client(args.small_port)
        assert self.small.metadata["role"] == "small"
        settings = self.small.metadata["settings"]
        assert settings["max_logprobs"] == 128 and settings["logprobs_mode"] == "raw_logprobs"
        assert not settings["enable_prefix_caching"]
        self.manifest = json.loads((args.data / "manifest.json").read_text())
        assert self.manifest["complete"] and self.manifest["contract"]["format"] == FORMAT
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "calls").mkdir()
        self.calls = []
        self.teachers = {}
        self.calibration = []
        self.began = time.monotonic()
        self.contract = dict(
            prepared_manifest_sha256=file_digest(args.data / "manifest.json"),
            source_sha256=file_digest(Path(__file__)),
            service=self.small.metadata,
            steps=args.steps,
            seed=args.seed,
            learning_rate=0.03,
            perturbation=0.1,
            bounds=[0, 2],
            initial="frozen ungated map, all gains one",
            selection="final fit-only projected SPSA iterate; calibration never changes gains",
            objective="document-balanced native top128+other KL plus .001 mean squared gain displacement",
            plan=self.manifest["contract"],
            deadline_utc=args.deadline_utc,
            calibration_reserve_seconds=180,
        )
        atomic_write(args.output / "contract.json", self.contract)

    def remaining(self):
        return self.a.deadline_utc - time.time()

    def load(self, row):
        path = self.a.data / row["file"]
        assert file_digest(path) == row["sha256"]
        obj = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        assert obj["uid"] == row["uid"] and obj["original_ids_sha256"] == row["original_ids_sha256"]
        return obj

    def call(self, route, body, label):
        assert self.remaining() > 10, "lease deadline reached; no new call"
        out = self.small.call(route, body)
        row = dict(label=label, request=body, response=out, wall_clock=time.time())
        self.calls.append(row)
        atomic_write(self.a.output / "calls" / f"{len(self.calls):05d}.json", row)
        atomic_write(
            self.a.output / "progress.json",
            dict(
                calls=len(self.calls),
                last_label=label,
                elapsed_seconds=time.monotonic() - self.began,
                remaining_seconds=self.remaining(),
            ),
        )
        return out

    def teacher(self, obj, terminal):
        key = (obj["uid"], terminal["kind"])
        if key not in self.teachers:
            ids = obj["original_ids"][: terminal["length"]]
            out = self.call(
                "/training-logits",
                dict(uid=obj["uid"], input_ids=ids, purpose="train"),
                dict(phase="native_teacher", uid=obj["uid"], split=obj["split"], kind=terminal["kind"]),
            )
            assert out["input_ids_sha256"] == digest(ids)
            self.teachers[key] = out
        return self.teachers[key]

    @contextmanager
    def arena(self, ids):
        artifact = "logit-" + uuid.uuid4().hex
        arena = fast.create_arena(self.a.directory / "small" / artifact, self.small.metadata, self.small.metadata, ids)
        try:
            yield artifact, arena
        finally:
            arena.close()
            shutil.rmtree(arena.directory)

    @contextmanager
    def captured(self, obj):
        with self.arena(obj["compact_ids"]) as (artifact, arena):
            receipt = self.call(
                "/teacher-capture",
                dict(uid=obj["uid"], artifact=artifact, input_ids=obj["compact_ids"], purpose="train"),
                dict(phase="compact_capture", uid=obj["uid"]),
            )
            assert len(receipt["rank_receipts"]) == 8
            for rank in range(8):
                for bank in range(8):
                    for kv, name in enumerate(("cached_k", "cached_v")):
                        actual = arena.tensor(f"source/{rank}/{6 * bank + 5}/{name}").flatten(1)
                        expected = obj["native"][:, 2 * bank + kv, rank * 128 : (rank + 1) * 128]
                        assert torch.equal(actual, expected), (
                            "fresh compressed native feature differs from frozen capture"
                        )
            del actual, expected
            yield arena

    def trial(self, obj, source, gains, variant, references=None):
        with self.arena(obj["compact_ids"]) as (artifact, arena):
            prediction = combine(obj["native"], obj["correction"], gains, obj["head_length"])
            for rank in range(8):
                arena.claim("target", rank)
                for visit in range(48):
                    for state in STATES:
                        arena.tensor(f"target/{rank}/{visit}/{state}").copy_(
                            source.tensor(f"source/{rank}/{visit}/{state}")
                        )
                for bank in range(8):
                    for kv, name in enumerate(("cached_k", "cached_v")):
                        arena.tensor(f"target/{rank}/{6 * bank + 5}/{name}").flatten(1).copy_(
                            prediction[:, 2 * bank + kv, rank * 128 : (rank + 1) * 128]
                        )
                arena.publish("target", rank, artifact)
            prediction_sha = _tensor_digest(prediction)
            values = []
            for terminal in obj["terminals"]:
                teacher = references[terminal["kind"]] if references else self.teacher(obj, terminal)
                physical = obj["compact_ids"] + obj["original_ids"][obj["prefix_length"] : terminal["length"]]
                label = dict(
                    phase="student",
                    uid=obj["uid"],
                    split=obj["split"],
                    kind=terminal["kind"],
                    variant=variant,
                    gains=gains.tolist(),
                    predicted_global_sha256=prediction_sha,
                    original_ids_sha256=digest(obj["original_ids"][: terminal["length"]]),
                )
                result = self.call(
                    "/training-logits",
                    dict(
                        uid=obj["uid"],
                        purpose="train",
                        input_ids=physical,
                        support_ids=teacher["support_ids"],
                        artifact=artifact,
                        prefix_length=len(obj["compact_ids"]),
                    ),
                    label,
                )
                assert result["support_ids"] == teacher["support_ids"] and len(result["load_receipts"]) == 8
                assert result["input_ids_sha256"] == digest(physical)
                kl = partition_kl(teacher["logprobs"], result["logprobs"])
                values.append(dict(**label, kl=kl, physical_ids_sha256=digest(physical)))
            return values

    def run(self):
        rows = self.manifest["records"]
        train = [r for r in rows if r["split"] == "fit"]
        cal = [r for r in rows if r["split"] == "calibration"]
        assert len(train) == 128 and len(cal) == 32
        generator = torch.Generator().manual_seed(self.a.seed)
        order = torch.randperm(len(train), generator=generator).tolist()
        gains = torch.ones(8, 2)
        first = torch.zeros_like(gains)
        second = first.clone()
        trace = []
        # Test the actual physical load before spending the lease on calibration.
        canary = self.load(rows[0])
        canary = dict(canary, terminals=canary["terminals"][:1])
        terminal = canary["terminals"][0]
        physical = canary["compact_ids"] + canary["original_ids"][canary["prefix_length"] : terminal["length"]]
        reference = self.call(
            "/training-logits",
            dict(uid=canary["uid"], input_ids=physical, purpose="train"),
            dict(phase="native_compact_reload_canary", uid=canary["uid"]),
        )
        with self.captured(canary) as source:
            check = self.trial(canary, source, torch.zeros(8, 2), "reload-canary", {terminal["kind"]: reference})
        assert len(check) == 1 and check[0]["kl"] < 1e-4, "native compact cache reload changed receiver distribution"
        atomic_write(self.a.output / "reload-canary.json", dict(passed=True, records=check, tolerance=1e-4))
        # One actual native teacher for each fixed terminal, reused unchanged for every candidate.
        for row in rows:
            obj = self.load(row)
            for terminal in obj["terminals"]:
                self.teacher(obj, terminal)
        for step in range(1, self.a.steps + 1):
            if self.remaining() < 180:
                break
            direction = (torch.randint(0, 2, gains.shape, generator=generator) * 2 - 1).float()
            perturb = [(gains + sign * 0.1 * direction).clamp(0, 2) for sign in (1, -1)]
            losses = [[], []]
            used = []
            for idx in order[4 * (step - 1) : 4 * step]:
                row = train[idx]
                obj = self.load(row)
                used.append(row["uid"])
                with self.captured(obj) as source:
                    for side, trial_gains in enumerate(perturb):
                        results = self.trial(obj, source, trial_gains, f"fit-{step}-{side}")
                        losses[side].append(sum(r["kl"] for r in results) / len(results))
            assert len(used) == 4, "fixed32 minibatches required"
            objective = [
                sum(v) / len(v) + 0.001 * float((p - 1).square().mean()) for v, p in zip(losses, perturb, strict=True)
            ]
            gradient = (objective[0] - objective[1]) / 0.2 * direction
            gains, first, second = update(gains, first, second, gradient, step)
            trace.append(dict(step=step, fit_ids=used, objective=objective, gains=gains.tolist()))
            atomic_write(self.a.output / "trace.json", trace)
            atomic_write(
                self.a.output / "gains.json",
                dict(
                    gains=gains.tolist(),
                    steps=step,
                    fit_only=True,
                    checkpoint_index_sha256=self.manifest["contract"]["checkpoint_index_sha256"],
                ),
            )
        assert trace, "no fit updates completed"
        for row in cal:
            obj = self.load(row)
            with self.captured(obj) as source:
                for name, value in (
                    ("compressed-control", torch.zeros(8, 2)),
                    ("frozen-map", torch.ones(8, 2)),
                    ("calibrated", gains),
                ):
                    self.calibration += self.trial(obj, source, value, name)
                    atomic_write(self.a.output / "calibration.json", self.calibration)
        summary = dict(
            complete=True,
            steps=len(trace),
            fit_documents=sum(len(r["fit_ids"]) for r in trace),
            calibration=summarized(self.calibration),
            calls=len(self.calls),
            elapsed_seconds=time.monotonic() - self.began,
            gains_sha256=file_digest(self.a.output / "gains.json"),
            actual_generated_answer_quality="pending",
            serving_latency="pending",
            calibration_not_used_for_fitting=True,
        )
        atomic_write(self.a.output / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "output", "directory"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--small-port", type=int, required=True)
    p.add_argument("--deadline-utc", type=float, required=True)
    p.add_argument("--steps", type=int, choices=(32,), default=32)
    p.add_argument("--seed", type=int, default=121010)
    p.add_argument("--threads", type=int, default=16)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    Experiment(args).run()
