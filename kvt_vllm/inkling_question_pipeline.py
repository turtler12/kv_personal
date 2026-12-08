"""Real capture, fixed rank16 fit and deployment for the registered residual.

Every public answer is downstream of one locked tune/excluded terminal check.
Existing linked artifacts/teacher terminals are read-only inputs.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import time
from pathlib import Path
from statistics import fmean

import torch
from torch import nn

from kvt_vllm import inkling_map as mapping
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm import inkling_selective_donor as donor
from kvt_vllm.inkling_linked_evidence import POLICY
from kvt_vllm.inkling_question_capture import VISITS
from kvt_vllm.inkling_question_residual import QuestionAffine, question_summary
from kvt_vllm.inkling_selective_development import stage_heads
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, load_rank, save_rank
from kvt_vllm.inkling_worker import _require
from scripts.inkling_question_residual_plan import BASE_INDEX, LINKED32, PRIOR_PLAN
from scripts.inkling_ridge_apply import _check_index, _load_map

PLAN = "9c3f36bd231d6695d8849689cbf825e104444a8bcfe58bc1e92187d28ccf0b51"
DECLARATION = "cbc59e7919cc7d5af0259ea350ec04b1dad4e7aff8a8fb1698e7e57bed7a46d3"
PUBLIC = (
    "locomo@off:conv-30-29",
    "longbench2_chat@off:66ebee0a5a08c7b9b35e1d05",
    "quality_chat@off:32665_BFH6JK2Z_3",
    "ruler@off:niah_multikey_1-8192-00001",
)


def read(path):
    return json.loads(Path(path).read_text())


def checked_plan(root):
    plan = read(root / "plan.json")
    pilot.check_plan(plan)
    _require(
        plan["plan_sha256"] == PLAN and plan["declaration"]["declaration_sha256"] == DECLARATION,
        "immutable question-residual registration changed",
    )
    return plan


def init(args, root):
    plan = checked_plan(root)
    prior = read(args.prior / "plan.json")
    pilot.check_plan(prior)
    _require(prior["plan_sha256"] == PRIOR_PLAN, "wrong existing teacher corpus")
    source = {j["uid"]: j for j in prior["items"]}
    terminals = [
        read(p) | {"physical_sha256": file_digest(p), "file": str(p.relative_to(args.prior))}
        for p in (args.prior / "logits/teacher").glob("*.json")
    ]
    _require(len(terminals) == 60, "exact60 preexisting teacher terminals required")
    teachers = {}
    for job in plan["items"]:
        old = source[job["uid"]]["distillation"]
        _require(old["split"] == job["residual_training"]["split"], "document partition changed")
        for boundary, length in enumerate((4096, 4160)):
            matches = [r for r in terminals if r["uid"] == job["uid"] and r["boundary"] == boundary]
            _require(len(matches) == 1, "missing/duplicate existing terminal")
            record = matches[0]
            _require(
                record["status"] == "ok"
                and record["role"] == "teacher"
                and record["actual_input_ids"] == old["teacher_ids"][:length]
                and record["actual_input_ids_sha256"] == digest(record["actual_input_ids"])
                and record["actual_input_ids_sha256"] == job["residual_training"]["teacher_terminal_hashes"][boundary]
                and record["identity"]["model_revision"] == args.small_revision
                and record["identity"]["world"] == 8,
                "teacher terminal identity/input mismatch",
            )
            teachers[digest([job["uid"], boundary])] = record
    stage_heads(plan, args.prior / "small", root / "small", args.checkpoint)
    atomic_write(
        root / "teacher-reuse.json",
        dict(complete=True, new_teacher_logits=0, records=teachers, prior_plan_sha256=PRIOR_PLAN),
    )


def features(root, checkpoint, plan):
    mini = read(root / "mini/engine.json")
    index = read(checkpoint / "index.json")
    _require(file_digest(checkpoint / "index.json") == BASE_INDEX, "wrong ridge")
    index = _check_index(checkpoint, index["run"]["provenance"])
    maps = {
        key: _load_map(checkpoint, index, key, ref)
        for key, ref in index["maps"].items()
        if int(key.split(".")[0]) in VISITS and key.split(".")[1] in ("cached_k", "cached_v")
    }
    out = root / "features"
    out.mkdir(exist_ok=True)
    records = {}
    for job in plan["items"]:
        ids, artifact = job["selective"]["donor_input_ids"], job["memory"]["source_artifact"]
        source = mapping.read_envelopes(root / "mini", artifact, mini["identity"], ids)
        _, sig, source = mapping._checked(source, ids)
        embpath = root / "mini" / (artifact + ".embeddings.pt")
        emb = torch.load(embpath, weights_only=True, map_location="cpu")
        _require(
            emb["info"]["token_hash"] == digest(ids)
            and emb["info"]["stride"] == 1
            and mapping._tensor_digest(emb["embeddings"]) == emb["info"]["sha256"],
            "source embedding mismatch",
        )
        e = emb["embeddings"].flatten(1).float()
        by_map = {}
        for key, value in maps.items():
            visit, state = key.split(".")
            neighbors = value["metadata"]["map"]["source_visits"]
            native = [
                torch.cat([s["snapshot"]["states"][v]["groups"][state].flatten(1) for s in source], 1).float()
                for v in neighbors
            ]
            _require(all(sig[v]["window"] is None for v in neighbors), "non-global source")
            x = torch.cat([*native, e], 1)
            pooled = donor.pool(x, job["memory"]["bins"])
            baseline = (pooled @ value["W"]).bfloat16()
            by_map[key] = dict(
                features=pooled,
                question=question_summary(x, job["selective"]["donor_question"], len(ids)),
                baseline=baseline,
                source_visits=neighbors,
            )
        path = out / (digest(job["uid"]) + ".pt")
        atomic_write(path, dict(uid=job["uid"], source_input_ids_sha256=digest(ids), maps=by_map), tensor=True)
        records[job["uid"]] = dict(
            file=path.name,
            sha256=file_digest(path),
            source_ranks=[s["rank_receipt"] for s in source],
            embeddings_sha256=file_digest(embpath),
        )
    atomic_write(out / "index.json", dict(plan_sha256=plan["plan_sha256"], records=records, complete=True))


def capture_readouts(args, root, plan):
    # Rebind only this dedicated process' worker extension, never shared/pinned engines.
    pilot.WORKER_EXTENSION = "kvt_vllm.inkling_question_capture.ResidualReadouts"
    args.role, args.tp, args.max_model_len = "small", 8, 8192
    llm, info = pilot.open_engine(args, root / "small", plan)
    maps = read(root / "mapping.json")
    records = {}
    for job in plan["items"]:
        records[job["uid"]] = {}
        for role in ("teacher", "student"):
            ids = job["replay"]["original_boundary"]["input_ids"] if role == "teacher" else job["boundary"]["input_ids"]
            _require(
                len(ids) >= 64 and ids[-64:] == job["replay"]["original_boundary"]["input_ids"][-64:],
                "native/student final64 token alignment changed",
            )
            directory = root / "readouts" / role
            directory.mkdir(parents=True, exist_ok=True)
            intent = directory / (digest(job["uid"]) + ".json")
            _require(not intent.exists(), "readout request previously attempted")
            atomic_write(intent, dict(status="attempting", uid=job["uid"], input_ids=ids, input_ids_sha256=digest(ids)))
            llm.collective_rpc("inkling_residual_begin", args=(job["uid"], digest(ids), len(ids), role == "student"))
            entry = maps["items"][job["uid"]]
            transfer = dict(
                inkling_action="load", inkling_artifact=entry["artifact"], inkling_prefix_length=job["prefix_length"]
            )
            began, ns = time.perf_counter(), time.time_ns()
            output = pilot.native_generate(llm, ids, {}, capture=True, transfer=transfer if role == "student" else None)
            ranks = llm.collective_rpc("inkling_residual_end", args=(str(directory),))
            _require(sorted(r["rank"] for r in ranks) == list(range(8)), "missing actual readout rank")
            record = dict(
                status="ok",
                uid=job["uid"],
                input_ids=ids,
                input_ids_sha256=digest(ids),
                identity=info["identity"],
                request_id=output.request_id,
                ranks=ranks,
                wall_seconds=time.perf_counter() - began,
                discarded_sampler_tokens=list(output.outputs[0].token_ids),
            )
            if role == "student":
                internal = pilot.loaded_request_id(output, entry["artifact"], job["prefix_length"], len(ids))
                record["loads"] = pilot.verify_loaded(
                    root / "small", entry["artifact"], entry["rank_receipts"], job, internal, ns
                )
            atomic_write(intent, record)
            records[job["uid"]][role] = record
            atomic_write(
                root / "readouts/index.json",
                dict(
                    plan_sha256=plan["plan_sha256"],
                    records=records,
                    complete=len(records) == 30 and all(len(r) == 2 for r in records.values()),
                ),
            )


def checked_tensor(path, expected):
    _require(file_digest(path) == expected, "physical tensor digest mismatch")
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def training_row(root, uid, visit, features_index, readouts_index):
    f = features_index["records"][uid]
    feature = checked_tensor(root / "features" / f["file"], f["sha256"])["maps"]
    arms = {}
    for role in ("teacher", "student"):
        refs = readouts_index["records"][uid][role]["ranks"]
        _require(sorted(r["rank"] for r in refs) == list(range(8)), "missing readout rank")
        arms[role] = []
        receipt = readouts_index["records"][uid][role]
        for ref in sorted(refs, key=lambda r: r["rank"]):
            value = checked_tensor(root / "readouts" / role / ref["file"], ref["sha256"])
            _require(
                value["uid"] == uid
                and value["rank"] == ref["rank"]
                and value["student"] == (role == "student")
                and value["input_ids_sha256"] == receipt["input_ids_sha256"]
                and value["length"] == len(receipt["input_ids"]),
                "readout identity/position mismatch",
            )
            arms[role].append(value["visits"][visit])
    student, teacher = arms["student"], arms["teacher"]
    q = torch.stack([r["q"] for r in student], 1).float()[None]
    sinks = torch.stack([r["sinks"] for r in student], 1).float()[None]
    target = torch.stack([r["target"] for r in teacher], 1).float()[None]
    keys = torch.stack([r["key"] for r in student], 1).float()[None]
    values = torch.stack([r["value"] for r in student], 1).float()[None]
    bias = torch.stack([r["bias"] for r in student])[None]
    _require(all(torch.equal(r["positions"], student[0]["positions"]) for r in student), "rank query positions differ")
    order = torch.cat((torch.arange(12, 44), torch.arange(12), torch.arange(44, keys.shape[1])))
    keys, values, bias = keys[:, order], values[:, order], bias[:, :, :, order]
    # Verify the exact baseline rows, and the local surrogate against real kernel output.
    for state, tensor in [("cached_k", keys), ("cached_v", values)]:
        _require(
            torch.equal(feature[f"{visit}.{state}"]["baseline"].reshape(32, 8, -1).float(), tensor[0, :32]),
            "actual restored baseline differs from source projection",
        )
    cached = fixed_evidence(q, keys[:, 32:], values[:, 32:], bias[:, :, :, 32:], sinks)
    own = torch.stack([r["target"] for r in student], 1).float()[None]
    replay = combined_readout(q, keys[:, :32], values[:, :32], bias[:, :, :, :32], cached)
    error = float((replay - own).square().mean() / own.square().mean().clamp_min(1e-5))
    _require(math.isfinite(error) and error < 0.0025, "real kernel/readout surrogate parity failed")
    return dict(
        uid=uid,
        features={s: feature[f"{visit}.{s}"] for s in ("cached_k", "cached_v")},
        q=q,
        bias=bias[:, :, :, :32],
        fixed=cached,
        target=target,
        baseline_parity_relative_mse=error,
    )


def fixed_evidence(q, key, value, bias, sinks):
    logits = torch.einsum("bqhd,bkhd->bhqk", q, key) * q.shape[-1] ** -0.5 + bias
    logits = torch.cat((logits, sinks.permute(0, 2, 1)[..., None]), -1)
    logmass = logits.logsumexp(-1)
    readout = torch.einsum("bhqk,bkhd->bqhd", logits.softmax(-1)[..., :-1], value)
    return dict(logmass=logmass.detach(), readout=readout.detach())


def combined_readout(q, key, value, bias, fixed):
    logits = torch.einsum("bqhd,bkhd->bhqk", q, key) * q.shape[-1] ** -0.5 + bias
    virtual_mass = logits.logsumexp(-1)
    weight = torch.sigmoid(virtual_mass - fixed["logmass"]).permute(0, 2, 1)[..., None]
    virtual = torch.einsum("bhqk,bkhd->bqhd", logits.softmax(-1), value)
    return weight * virtual + (1 - weight) * fixed["readout"]


def row_loss(models, row):
    predictions = []
    for state in ("cached_k", "cached_v"):
        f = row["features"][state]
        predictions.append(
            models[state](f["features"][None], f["question"][None], f["baseline"][None]).reshape(1, 32, 8, -1)
        )
    prediction = combined_readout(row["q"], *predictions, row["bias"], row["fixed"])
    return (prediction - row["target"]).square().mean() / row["target"].square().mean().clamp_min(1e-5)


def fit_visit(rows, split, settings):
    torch.manual_seed(settings["seed"])
    models = nn.ModuleDict(
        {
            s: QuestionAffine(
                rows[0]["features"][s]["features"].shape[-1],
                rows[0]["features"][s]["question"].numel(),
                rows[0]["features"][s]["baseline"].shape[-1],
                rank=16,
            )
            for s in ("cached_k", "cached_v")
        }
    )
    by_uid = {row["uid"]: row for row in rows}
    fit = [by_uid[u] for u in split["fit"]]
    tune = [by_uid[u] for u in split["tune"]]
    for state, model in models.items():
        model.set_normalization(
            torch.stack([r["features"][state]["features"] for r in fit]),
            torch.stack([r["features"][state]["question"] for r in fit]),
        )
    optimizer = torch.optim.AdamW(
        models.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )

    def metric(group):
        with torch.no_grad():
            return fmean(float(row_loss(models, r)) for r in group)

    best = metric(tune)
    best_state = copy.deepcopy(models.state_dict())
    history = [dict(epoch=0, tune_loss=best, fit_loss=metric(fit))]
    selected = 0
    for epoch in range(1, settings["max_epochs"] + 1):
        optimizer.zero_grad()
        for row in fit:
            (row_loss(models, row) / len(fit)).backward()
        torch.nn.utils.clip_grad_norm_(models.parameters(), settings["max_grad_norm"])
        optimizer.step()
        score = metric(tune)
        _require(math.isfinite(score), "nonfinite residual fit")
        history.append(dict(epoch=epoch, tune_loss=score))
        if score < best:
            best, best_state, selected = score, copy.deepcopy(models.state_dict()), epoch
    models.load_state_dict(best_state)
    return models, dict(history=history, selected_epoch=selected, tune_loss=best, fit_loss=metric(fit))


def fit(root, plan):
    fi, ri = read(root / "features/index.json"), read(root / "readouts/index.json")
    _require(
        fi["complete"] and ri["complete"] and fi["plan_sha256"] == ri["plan_sha256"] == PLAN, "incomplete real captures"
    )
    out = root / "adapter"
    out.mkdir(exist_ok=False)
    records = {}
    # Excluded documents are never read for training or normalization.
    split = plan["declaration"]["split"]
    for visit in VISITS:
        rows = [training_row(root, u, visit, fi, ri) for u in split["fit"] + split["tune"]]
        models, metrics = fit_visit(rows, split, plan["declaration"]["training"])
        path = out / f"visit{visit}.pt"
        atomic_write(
            path,
            dict(
                weights=models.state_dict(),
                dimensions={s: [m.source.shape[0], m.question.shape[0], m.output.shape[1]] for s, m in models.items()},
            ),
            tensor=True,
        )
        records[str(visit)] = dict(
            file=path.name,
            sha256=file_digest(path),
            metrics=metrics,
            real_kernel_parity={r["uid"]: r["baseline_parity_relative_mse"] for r in rows},
        )
        atomic_write(
            out / "index.json",
            dict(
                format="inkling-question-affine-checkpoint-v1",
                plan_sha256=PLAN,
                declaration_sha256=DECLARATION,
                base_index_sha256=BASE_INDEX,
                rank=16,
                records=records,
                complete=len(records) == 8,
                fit_documents=split["fit"],
                tune_documents=split["tune"],
                excluded_documents_not_loaded=True,
                features_index_sha256=file_digest(root / "features/index.json"),
                readouts_index_sha256=file_digest(root / "readouts/index.json"),
            ),
        )


def load_models(adapter):
    index = read(adapter / "index.json")
    _require(
        index["complete"]
        and index["plan_sha256"] == PLAN
        and index["declaration_sha256"] == DECLARATION
        and index["base_index_sha256"] == BASE_INDEX
        and index["rank"] == 16
        and set(index["records"]) == set(map(str, VISITS)),
        "invalid locked residual adapter",
    )
    result = {}
    for visit, ref in index["records"].items():
        value = checked_tensor(adapter / ref["file"], ref["sha256"])
        pair = nn.ModuleDict({s: QuestionAffine(*dims, rank=16) for s, dims in value["dimensions"].items()})
        pair.load_state_dict(value["weights"], strict=True)
        result[int(visit)] = pair.eval()
    return result


@torch.inference_mode()
def apply(root, plan, adapter):
    models = load_models(adapter)
    fi, baseline, small = (
        read(root / "features/index.json"),
        read(root / "mapping.json"),
        read(root / "small/engine.json"),
    )
    _require(
        fi["plan_sha256"] == baseline["plan_sha256"] == plan["plan_sha256"]
        and baseline["mapper_digest"] == digest([POLICY, BASE_INDEX]),
        "base/feature plan or mapper changed",
    )
    adapter_sha = file_digest(adapter / "index.json")
    adapter_id = digest([baseline["mapper_digest"], adapter_sha])
    report = dict(plan_sha256=plan["plan_sha256"], mapper_digest=adapter_id, items={})
    for job in plan["items"]:
        ref = fi["records"][job["uid"]]
        feat = checked_tensor(root / "features" / ref["file"], ref["sha256"])["maps"]
        entry = baseline["items"][job["uid"]]
        predictions = {}
        for visit, pair in models.items():
            for state, model in pair.items():
                f = feat[f"{visit}.{state}"]
                y = model(f["features"][None], f["question"][None], f["baseline"][None])[0].bfloat16()
                _require(torch.isfinite(y).all(), "nonfinite live correction")
                predictions[(visit, state)] = y.reshape(32, 8, -1)
        artifact = "question-" + digest([entry["artifact"], adapter_id])
        translation = {
            **entry["translation"],
            "mapper_sha256": adapter_id,
            "question_residual": dict(
                adapter_index_sha256=adapter_sha,
                base_mapper_sha256=baseline["mapper_digest"],
                base_artifact=entry["artifact"],
                source_input_ids_sha256=digest(job["selective"]["donor_input_ids"]),
                rank=16,
                changed_visits=list(VISITS),
                changed_rows=[12, 44],
                exact_native_head_and_evidence_ids_unchanged=True,
                question_conditioning_reads_only_observed_donor_question=True,
                source_future_answer_lookahead=False,
                virtual_rows_are_original_position_causal_states=False,
            ),
        }
        ranks, preservation = [], []
        for ref in entry["rank_receipts"]:
            snap = load_rank(root / "small", entry["artifact"], ref)
            rank = ref["rank"]

            def untouched(snapshot, changed=predictions):
                return {
                    f"{visit}.{state}": mapping._tensor_digest(value[:12] if (visit, state) in changed else value)
                    for visit, record in enumerate(snapshot["states"])
                    for state, value in record["groups"].items()
                }

            before = untouched(snap)
            for (visit, state), values in predictions.items():
                array = snap["states"][visit]["groups"][state]
                _require(array.shape[0] == 44, "expected exact12+32 global prefix")
                array = array.clone()
                array[12:44] = values[:, rank].reshape_as(array[12:44])
                snap["states"][visit]["groups"][state] = array
            _require(untouched(snap) == before, "correction changed native opening/local/convolution state")
            preservation.append(dict(rank=rank, unchanged_state_slice_sha256=before, changed_rows=[12, 44]))
            snap["request_id"] = artifact
            snap["translation"] = translation
            ranks.append(
                save_rank(
                    root / "small",
                    artifact,
                    snap,
                    small["identity"],
                    digest(job["boundary"]["input_ids"][: job["prefix_length"]]),
                )
            )
        report["items"][job["uid"]] = {
            **entry,
            "artifact": artifact,
            "rank_receipts": ranks,
            "translation": translation,
            "state_preservation": preservation,
        }
    atomic_write(root / "residual-mapping.json", report)


def terminal_summary(records):
    _require(records and all(r["status"] == "ok" for r in records), "incomplete terminal records")
    grouped = {}
    for record in records:
        grouped.setdefault(record["uid"], {}).setdefault(record["arm"], []).append(record)
    _require(
        len(grouped) == 6
        and all(
            set(arms) == {"baseline", "candidate"}
            and all(sorted(r["boundary"] for r in values) == [0, 1] for values in arms.values())
            for arms in grouped.values()
        ),
        "need exact6 documents x2 boundaries x2 matched arms",
    )
    metrics = {
        arm: dict(
            mean_kl=fmean(fmean(r["kl"] for r in arms[arm]) for arms in grouped.values()),
            teacher_top1_disagreement=fmean(
                fmean(r["teacher_top1_disagreement"] for r in arms[arm]) for arms in grouped.values()
            ),
        )
        for arm in ("baseline", "candidate")
    }
    return dict(
        metrics=metrics,
        strict_kl_improvement=metrics["candidate"]["mean_kl"] < metrics["baseline"]["mean_kl"],
        no_top1_regression=metrics["candidate"]["teacher_top1_disagreement"]
        <= metrics["baseline"]["teacher_top1_disagreement"],
        n_documents=6,
        actual_terminal_requests=len(records),
    )


def terminals(args, root, plan, split):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    from kvt_vllm.inkling_logit_distillation import boundary_job, partition_kl

    _require(split in ("tune", "excluded"), "unregistered evaluation split")
    if split == "excluded":
        tune = read(root / "tune-verdict.json")
        _require(
            tune["passed"] and tune["adapter_index_sha256"] == file_digest(root / "adapter/index.json"),
            "excluded comparison requires tune-accepted locked weights",
        )
    teacher = read(root / "teacher-reuse.json")["records"]
    prior = {j["uid"]: j for j in read(args.prior / "plan.json")["items"]}
    mapping_by_arm = {
        arm: read(root / name)["items"]
        for arm, name in [("baseline", "mapping.json"), ("candidate", "residual-mapping.json")]
    }
    args.role, args.tp, args.max_model_len = "small", 8, 8192
    llm, info = pilot.open_engine(args, root / "small", plan)
    rows = []
    for job in plan["items"]:
        if job["uid"] not in plan["declaration"]["split"][split]:
            continue
        current = copy.deepcopy(job)
        current["distillation"] = prior[job["uid"]]["distillation"]
        for boundary in (0, 1):
            j = boundary_job(current, boundary)
            ids = j["boundary"]["input_ids"]
            native = teacher[digest([job["uid"], boundary])]
            for arm in ("baseline", "candidate"):
                output_path = root / "terminals" / split / (digest([job["uid"], boundary, arm]) + ".json")
                output_path.parent.mkdir(parents=True, exist_ok=True)
                _require(not output_path.exists(), "terminal attempted already; no retry")
                entry = mapping_by_arm[arm][job["uid"]]
                support = native["token_ids"]
                settings = dict(
                    max_tokens=1,
                    temperature=0,
                    seed=42,
                    ignore_eos=True,
                    detokenize=False,
                    logprob_token_ids=support,
                    extra_args={
                        "kv_transfer_params": dict(
                            inkling_action="load",
                            inkling_artifact=entry["artifact"],
                            inkling_prefix_length=job["prefix_length"],
                        )
                    },
                )
                record = dict(
                    status="attempting",
                    uid=job["uid"],
                    boundary=boundary,
                    arm=arm,
                    split=split,
                    actual_input_ids=ids,
                    actual_input_ids_sha256=digest(ids),
                    identity=info["identity"],
                    teacher_input_ids_sha256=native["actual_input_ids_sha256"],
                    teacher_sha256=native["physical_sha256"],
                    adapter_index_sha256=file_digest(root / "adapter/index.json"),
                    sampling=settings,
                    original_terminal_ids_sha256=digest(current["distillation"]["teacher_ids"][: 4096 + 64 * boundary]),
                )
                _require(
                    record["original_terminal_ids_sha256"] == native["actual_input_ids_sha256"],
                    "teacher boundary changed",
                )
                atomic_write(output_path, record)
                start, ns = time.perf_counter(), time.time_ns()
                try:
                    output = llm.generate(
                        [TokensPrompt(prompt_token_ids=ids)], [SamplingParams(**settings)], use_tqdm=False
                    )[0]
                    _require(
                        list(output.prompt_token_ids) == ids and output.finished and len(output.outputs) == 1,
                        "terminal input changed",
                    )
                    result = output.outputs[0]
                    _require(len(result.token_ids) == len(result.logprobs) == 1, "expected exactly1 terminal")
                    logs = [float(result.logprobs[0][t].logprob) for t in support]
                    internal = pilot.loaded_request_id(output, entry["artifact"], job["prefix_length"], len(ids))
                    loads = pilot.verify_loaded(
                        root / "small", entry["artifact"], entry["rank_receipts"], j, internal, ns
                    )
                    record.update(
                        status="ok",
                        request_id=output.request_id,
                        token_ids=support,
                        logprobs=logs,
                        kl=partition_kl(native["logprobs"], logs),
                        load_receipts=loads,
                        greedy_top1_token_id=int(result.token_ids[0]),
                        teacher_top1_token_id=support[0],
                        teacher_top1_disagreement=int(result.token_ids[0]) != support[0],
                    )
                except BaseException as error:
                    record.update(status="error", error=repr(error))
                    raise
                finally:
                    record["wall_seconds"] = time.perf_counter() - start
                    atomic_write(output_path, record)
                rows.append(record)
    verdict = terminal_summary(rows)
    verdict.update(
        passed=verdict["strict_kl_improvement"] and (split == "tune" or verdict["no_top1_regression"]),
        adapter_index_sha256=file_digest(root / "adapter/index.json"),
        split=split,
        records_sha256={p.name: file_digest(p) for p in (root / "terminals" / split).glob("*.json")},
    )
    atomic_write(root / (split + "-verdict.json"), verdict)


def prepare_qa(args, root):
    verdict = read(root / "excluded-verdict.json")
    _require(
        verdict["passed"] and verdict["adapter_index_sha256"] == file_digest(root / "adapter/index.json"),
        "public QA requires accepted locked excluded comparison",
    )
    linked = read(args.linked / "plan.json")
    pilot.check_plan(linked)
    _require(linked["plan_sha256"] == LINKED32, "wrong immutable public linked32")
    items = {j["uid"]: j for j in linked["items"]}
    plan = pilot.freeze_plan(
        {
            **{k: v for k, v in linked.items() if k != "plan_sha256"},
            "items": [items[u] for u in PUBLIC],
            "scope": "four fixed first-long-task residual QA; no further fitting",
            "question_residual_adapter_sha256": file_digest(root / "adapter/index.json"),
        }
    )
    qa = root / "qa"
    qa.mkdir(exist_ok=False)
    atomic_write(qa / "plan.json", plan)
    mini = qa / "mini"
    mini.mkdir()
    shutil.copy2(args.linked / "mini/engine.json", mini / "engine.json")
    capture = read(args.linked / "mini/capture.json")
    _require(capture["complete"] and capture["plan_sha256"] == LINKED32, "public sources incomplete")
    for job in plan["items"]:
        artifact = job["memory"]["source_artifact"]
        rec = capture["records"][job["uid"]]
        _require(rec["input_ids"] == job["selective"]["donor_input_ids"], "changed public donor IDs")
        for suffix in (".rank0.pt", ".rank0.json", ".embeddings.pt"):
            source = args.linked / "mini" / (artifact + suffix)
            shutil.copy2(source, mini / source.name)
            _require(file_digest(source) == file_digest(mini / source.name), "source copy mismatch")
    atomic_write(
        mini / "capture.json",
        {**capture, "plan_sha256": plan["plan_sha256"], "records": {u: capture["records"][u] for u in PUBLIC}},
    )
    stage_heads(plan, args.linked / "small", qa / "small", args.checkpoint)
    base = read(args.linked / "mapping.json")
    original = {u: base["items"][u] for u in PUBLIC}
    for entry in original.values():
        for rank in entry["rank_receipts"]:
            for extension in (".pt", ".json"):
                filename = entry["artifact"] + ".rank" + str(rank["rank"]) + extension
                shutil.copy2(args.linked / "small" / filename, qa / "small" / filename)
    atomic_write(qa / "mapping.json", {**base, "plan_sha256": plan["plan_sha256"], "items": original})
    features(qa, args.checkpoint, plan)
    apply(qa, plan, root / "adapter")
    (qa / "mapping.json").rename(qa / "baseline-mapping.json")
    (qa / "residual-mapping.json").rename(qa / "mapping.json")
    atomic_write(
        qa / "reference-reuse.json",
        dict(
            original_linked_plan_sha256=LINKED32,
            unchanged_generation=True,
            original_uids=list(PUBLIC),
            new_public_mini_requests=0,
            new_public_small_requests=4,
            baseline_and_evidence_controls="immutable linked32 original-UID matched official references",
            checkpoint_locked_before_public=True,
            excluded_verdict_sha256=file_digest(root / "excluded-verdict.json"),
        ),
    )


def qa_complete(root):
    qa = root / "qa"
    plan = read(qa / "plan.json")
    adapter_sha = file_digest(root / "adapter/index.json")
    records = {}
    _require([j["uid"] for j in plan["items"]] == list(PUBLIC), "fixed public4 population changed")
    for job in plan["items"]:
        path = qa / "replay-responses/mapped_replay" / (digest(job["uid"]) + ".json")
        record = read(path)
        _require(
            record["status"] == "ok"
            and record["uid"] == job["uid"]
            and record["plan_sha256"] == plan["plan_sha256"]
            and record["actual_input_ids"] == job["boundary"]["input_ids"]
            and record["generation"] == job["generation"]
            and len(record["load_receipts"]) == 8
            and record["mapping_receipt"]["translation"]["question_residual"]["adapter_index_sha256"] == adapter_sha,
            "public answer lacks original-ID matched actual residual/rank proof",
        )
        records[job["uid"]] = file_digest(path)
    atomic_write(
        qa / "completion.json",
        dict(
            complete=True,
            n=4,
            plan_sha256=plan["plan_sha256"],
            adapter_index_sha256=adapter_sha,
            records=records,
            public_baseline_requests=0,
            public_donor_requests=0,
            actual_new_small_answers=4,
            official_scoring_pending=True,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "phase",
        choices=[
            "init",
            "donor",
            "map",
            "readouts",
            "fit",
            "apply",
            "tune",
            "excluded",
            "qa-prepare",
            "qa",
            "qa-check",
        ],
    )
    for name in ("directory", "prior", "checkpoint", "engine-config", "linked"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--model")
    p.add_argument("--revision")
    p.add_argument("--small-revision", default="885d78bfca61a7e9a498e33cfa7ad35850533b8c")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--batch-tokens", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.96)
    p.add_argument("--max-model-len", type=int, default=8192)
    args = p.parse_args()
    root = args.directory
    plan = checked_plan(root)
    if args.phase in {"donor", "readouts", "tune", "excluded", "qa"}:
        _require(read(root.parent / "trigger.json")["passed"], "GPU phase requires verified complete32 trigger")
    if args.phase == "init":
        init(args, root)
    elif args.phase == "donor":
        donor.capture(args, plan, root)
    elif args.phase == "map":
        donor.map_memory(args, plan, root, policy=POLICY)
        features(root, args.checkpoint, plan)
    elif args.phase == "readouts":
        capture_readouts(args, root, plan)
    elif args.phase == "fit":
        fit(root, plan)
    elif args.phase == "apply":
        apply(root, plan, root / "adapter")
    elif args.phase in ("tune", "excluded"):
        terminals(args, root, plan, args.phase)
    elif args.phase == "qa-prepare":
        prepare_qa(args, root)
    elif args.phase == "qa-check":
        qa_complete(root)
    elif args.phase == "qa":
        from kvt_vllm.inkling_replay_batch import run

        verdict = read(root / "excluded-verdict.json")
        _require(
            verdict["passed"] and verdict["adapter_index_sha256"] == file_digest(root / "adapter/index.json"),
            "QA checkpoint acceptance changed",
        )
        args.directory = root / "qa"
        args.plan = args.directory / "plan.json"
        args.arms = ["mapped_replay"]
        args.quality_batch = args.mapped_batch = 4
        args.tp = 8
        run(args)


if __name__ == "__main__":
    main()
