"""Fixed native-content gain fit with32 training and16 held-out documents."""

import argparse
import json
import time
from pathlib import Path

import torch

from kvt_vllm.inkling_content_logit import ORDINALS, content_terminals
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_receiver_logit_fit import Experiment, update
from scripts.inkling_receiver_logit_prepare import FORMAT


def read(path):
    return json.loads(path.read_text())


def materialize(a):
    from tokenizers import Tokenizer

    plan = read(a.capture / "plan.json")
    summary = read(a.capture / "capture-summary.json")
    base = read(a.original / "manifest.json")
    assert summary["complete"] and summary["n"] == len(summary["records"]) == 48
    assert summary["plan_sha256"] == plan["plan_sha256"]
    assert {r["uid"] for r in summary["records"]} == {r["uid"] for r in plan["items"]}
    deployment = read(a.capture / "deployment.json")
    assert deployment["identity"]["model_revision"] == "885d78bfca61a7e9a498e33cfa7ad35850533b8c"
    assert deployment["identity"]["world"] == 8 and not deployment["settings"]["enable_prefix_caching"]
    assert plan["prepared_manifest_sha256"] == file_digest(a.original / "manifest.json")
    assert file_digest(a.tokenizer / "tokenizer.json") == plan["tokenizer_json_sha256"]
    tokenizer = Tokenizer.from_file(str(a.tokenizer / "tokenizer.json"))
    items = {item["uid"]: item for item in plan["items"]}
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for receipt in summary["records"]:
        path = a.capture / receipt["file"]
        assert file_digest(path) == receipt["sha256"]
        record = read(path)
        item = items[record["uid"]]
        response = record["response"]
        assert response["uid"] == record["uid"] == receipt["uid"]
        assert response["input_ids_sha256"] == item["input_ids_sha256"]
        assert response["implementation_sha256"] == deployment["implementation_sha256"]
        assert response["generation"] == plan["native_generation"] and not response["cache_injection"]
        assert record["plan_sha256"] == plan["plan_sha256"]
        generated = response["generated_ids"]
        supervision = content_terminals(item["input_ids"], generated, tokenizer, set(plan["special_ids"]))
        assert supervision == record["supervision"] and supervision["eligible"], (
            "missing content; no silent doc replacement"
        )
        old = item["original_record"]
        source = a.original / old["file"]
        assert file_digest(source) == old["sha256"]
        obj = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
        assert obj["uid"] == item["uid"] and obj["split"] == item["split"] and obj["family"] == item["family"]
        assert obj["original_ids_sha256"] == old["original_ids_sha256"]
        ids = item["input_ids"] + generated
        n = obj["prefix_length"]
        assert obj["original_ids"][:n] == ids[:n] and digest(item["input_ids"]) == item["input_ids_sha256"]
        obj = dict(
            obj,
            original_ids=ids,
            original_ids_sha256=digest(ids),
            terminals=supervision["terminals"],
            teacher_continuation_receipt_sha256=receipt["sha256"],
            source_tensor_sha256=old["sha256"],
        )
        filename = digest(obj["uid"]) + ".pt"
        torch.save(obj, a.output / filename)
        rows.append(
            dict(
                old,
                file=filename,
                sha256=file_digest(a.output / filename),
                original_ids_sha256=obj["original_ids_sha256"],
                terminals=obj["terminals"],
                teacher_continuation_receipt_sha256=receipt["sha256"],
            )
        )
    contract = dict(
        base["contract"],
        format=FORMAT,
        protocol="fixed-native-content-v3b",
        source_plan_sha256=plan["plan_sha256"],
        capture_summary_sha256=file_digest(a.capture / "capture-summary.json"),
        fit_ids=[r["uid"] for r in rows if r["split"] == "fit"],
        calibration_ids=[r["uid"] for r in rows if r["split"] == "calibration"],
        source_sha256=file_digest(Path(__file__)),
        native_content_ordinals=list(ORDINALS),
        real_teacher_forcing=True,
        structural_markers_excluded=True,
    )
    atomic_write(a.output / "manifest.json", dict(complete=True, contract=contract, records=rows))


def summarize(records):
    result = {}
    for arm in sorted({r["variant"] for r in records}):
        rows = [r for r in records if r["variant"] == arm]
        by_doc = {}
        for row in rows:
            by_doc.setdefault(row["uid"], []).append(row["kl"])
        result[arm] = dict(
            documents=len(by_doc),
            terminals=len(rows),
            document_mean_kl=sum(sum(v) / len(v) for v in by_doc.values()) / len(by_doc),
            by_kind={
                kind: dict(n=len(values), mean_kl=sum(values) / len(values))
                for kind in sorted({r["kind"] for r in rows})
                if (values := [r["kl"] for r in rows if r["kind"] == kind])
            },
        )
    return result


def diagnostic_gains(gains):
    ones = torch.ones_like(gains)
    key, value = ones.clone(), ones.clone()
    key[:, 0], value[:, 1] = gains[:, 0], gains[:, 1]
    return [
        ("compressed-control", torch.zeros_like(gains)),
        ("frozen-map", ones),
        ("key-only", key),
        ("value-only", value),
        ("calibrated", gains),
    ]


class ContentExperiment(Experiment):
    def run(self):
        assert self.manifest["contract"]["protocol"] == "fixed-native-content-v3b"
        rows = self.manifest["records"]
        train = [r for r in rows if r["split"] == "fit"]
        cal = [r for r in rows if r["split"] == "calibration"]
        assert len(train) == 32 and len(cal) == 16
        assert all(r["terminals"] and all(t["kind"].startswith("native_") for t in r["terminals"]) for r in rows)
        self.contract.update(
            protocol="fixed-native-content-v3b",
            steps=16,
            batch_documents=2,
            objective="native content top128+other document-balanced KL + .001 gain displacement",
            calibration_reserve_seconds=150,
            CPU_threads=1,
            source_sha256=file_digest(Path(__file__)),
        )
        atomic_write(self.a.output / "contract.json", self.contract)
        generator = torch.Generator().manual_seed(self.a.seed)
        order = torch.randperm(len(train), generator=generator).tolist()
        gains = torch.ones(8, 2)
        first, second = torch.zeros_like(gains), torch.zeros_like(gains)
        trace = []
        # Real same-history native reload gate at an informative content position.
        obj = self.load(train[0])
        term = obj["terminals"][0]
        physical = obj["compact_ids"] + obj["original_ids"][obj["prefix_length"] : term["length"]]
        reference = self.call(
            "/training-logits",
            dict(uid=obj["uid"], input_ids=physical, purpose="train"),
            dict(phase="native_compact_reload_canary", uid=obj["uid"]),
        )
        canary = dict(obj, terminals=[term])
        with self.captured(canary) as source:
            check = self.trial(canary, source, torch.zeros(8, 2), "reload-canary", {term["kind"]: reference})
        assert check[0]["kl"] < 1e-4
        atomic_write(self.a.output / "reload-canary.json", dict(passed=True, records=check, tolerance=1e-4))
        for row in train:
            obj = self.load(row)
            for term in obj["terminals"]:
                self.teacher(obj, term)
        for step in range(1, 17):
            if self.remaining() < 150:
                break
            direction = (torch.randint(0, 2, gains.shape, generator=generator) * 2 - 1).float()
            perturb = [(gains + sign * 0.1 * direction).clamp(0, 2) for sign in (1, -1)]
            losses = [[], []]
            used = []
            for idx in order[2 * (step - 1) : 2 * step]:
                obj = self.load(train[idx])
                used.append(obj["uid"])
                with self.captured(obj) as source:
                    for side, trial in enumerate(perturb):
                        results = self.trial(obj, source, trial, f"fit-{step}-{side}")
                        losses[side].append(sum(r["kl"] for r in results) / len(results))
            objectives = [
                sum(v) / len(v) + 0.001 * float((p - 1).square().mean()) for v, p in zip(losses, perturb, strict=True)
            ]
            gains, first, second = update(gains, first, second, (objectives[0] - objectives[1]) / 0.2 * direction, step)
            trace.append(dict(step=step, fit_ids=used, objective=objectives, gains=gains.tolist()))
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
        assert trace
        for row in cal:
            obj = self.load(row)
            for term in obj["terminals"]:
                self.teacher(obj, term)
            with self.captured(obj) as source:
                for arm, value in diagnostic_gains(gains):
                    self.calibration += self.trial(obj, source, value, arm)
                    atomic_write(self.a.output / "calibration.json", self.calibration)
        scores = summarize(self.calibration)
        nominated = scores["calibrated"]["document_mean_kl"] < 0.99 * min(
            scores[k]["document_mean_kl"] for k in ("compressed-control", "frozen-map")
        )
        atomic_write(
            self.a.output / "summary.json",
            dict(
                complete=True,
                steps=len(trace),
                fit_documents=2 * len(trace),
                calibration=scores,
                calls=len(self.calls),
                gains_sha256=file_digest(self.a.output / "gains.json"),
                nominated_for_development=nominated,
                actual_answer_quality="pending",
                elapsed_seconds=time.monotonic() - self.began,
                calibration_not_used_for_fitting=True,
                all_decisions_are_native_content=True,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "fit"))
    p.add_argument("--output", type=Path, required=True)
    for name in ("capture", "original", "tokenizer", "data", "directory"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--small-port", type=int)
    p.add_argument("--deadline-utc", type=float)
    p.add_argument("--seed", type=int, default=121010)
    p.add_argument("--steps", type=int, choices=(16,), default=16)
    args = p.parse_args()
    torch.set_num_threads(1)
    materialize(args) if args.mode == "prepare" else ContentExperiment(args).run()
