"""CPU-only preregistration for a learned linked K/V correction; never launches models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_linked_evidence import POLICY, select
from kvt_vllm.inkling_question_residual import FORMAT
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require

PRIOR_PLAN = "761573f2bd7fd674b79c9af86a160c7a302227b1a52838a9d4b1983b021b4be9"
BASE_INDEX = "485065f8099b4abf9582553f2a25f38e1f4af20c69e90f548d2d57f596ff4b80"
LINKED32 = "8796a62c7e4ba6ba6a80fa39fc91135300b4c16c3e27084e5f9af19816df2544"


def prepare(prior, tokenizer):
    pilot.check_plan(prior)
    _require(prior["plan_sha256"] == PRIOR_PLAN, "wrong existing nonbenchmark corpus plan")
    split = prior["declaration"]["split"]
    _require(
        [len(split[k]) for k in ("fit", "tune", "excluded")] == [18, 6, 6] and len(set(sum(split.values(), []))) == 30,
        "frozen independent document split differs",
    )
    items = []
    for old in prior["items"]:
        source = old["distillation"]
        ids = source["teacher_ids"][:4096]
        _require(
            source["original_start"] == 8192 and len(source["teacher_ids"]) == 4160,
            "existing teacher terminals do not match proposed corpus windows",
        )
        b = dict(
            uid=old["uid"],
            eval_id=old["replay"]["original_boundary"]["eval_id"],
            input_ids=ids,
            input_ids_sha256=digest(ids),
            native_head_tokens=12,
            mapped_context_tokens=4020,
            native_suffix_tokens=64,
            prompt_tokens=4096,
            prompt_sha256=digest(ids),
        )
        original = pilot._job(
            old["uid"], b, dict(max_tokens=1, temperature=0, seed=42), item_id=old["uid"], messages=[]
        )
        job = select(original, tokenizer)
        job["residual_training"] = dict(
            document_id=old["uid"],
            split=source["split"],
            original_document_input_ids_sha256=source["document_input_ids_sha256"],
            original_start=8192,
            teacher_terminal_hashes=[digest(source["teacher_ids"][:n]) for n in (4096, 4160)],
            native_teacher_logits_reused_only_if_exact_hash=True,
            question_positions=job["selective"]["donor_question"],
        )
        items.append(job)
    _require({j["uid"] for j in items} == set(sum(split.values(), [])), "training population changed")
    declaration = dict(
        format=FORMAT,
        version=1,
        prior_corpus_plan_sha256=PRIOR_PLAN,
        base_index_sha256=BASE_INDEX,
        linked_policy=POLICY,
        split=split,
        rank=16,
        global_target_visits=[5, 11, 17, 23, 29, 35, 41, 47],
        residual_states=["cached_k", "cached_v"],
        target_virtual_slots=32,
        donor_budget=1024,
        initialization="exact zero delta; frozen ridge BF16 values identical",
        conditioned_on="actual native Mini question-span K/V + t/t-1 embedding summary, same observed1024 donor",
        deployment="per-question affine residual on pooled Mini source features; same receiver/donor IDs and matched controls",
        training_objective="document-balanced native attention-output readout relative MSE, actual baseline student queries/evidence",
        objective_limit="local surrogate only; requires true terminal-logit KL and public retained-answer validation",
        actual_target_requirement="native Small kernel output at aligned original final64 positions; existing q-only probes insufficient",
        existing_label_reuse="prior30x2 native top128+other terminals and actual12-token heads only when SHA/input IDs match",
        trigger=dict(
            plan_sha256=LINKED32,
            condition="official complete paired32 contains at least one native-full case where linked fails and same-evidence control passes",
            no_trigger_if_only_joint_information_loss=True,
        ),
        priorities=["native256", "linked256", "natural validation", "sealed confirmation", "already queued timing"],
        maximum_new_nonbenchmark_requests=dict(
            mini_bounded=30,
            small_teacher_readout=30,
            small_student_readout=30,
            small_tune_terminal=24,
            small_excluded_terminal=24,
            new_native_teacher_logits=0,
            new_native_heads=0,
        ),
        training=dict(
            seed=73,
            max_epochs=100,
            optimizer="AdamW",
            learning_rate=0.001,
            weight_decay=0.005,
            max_grad_norm=1.0,
            early_selection="best tune local-readout loss; initial zero residual is eligible",
        ),
        acceptance=dict(
            tune="strict document-balanced real terminal KL improvement vs unchanged linked ridge",
            excluded="single locked comparison; no increase in teacher-top1 disagreement, strict mean KL improvement",
            public="only after lock: same exact long32 donor/receiver IDs and evidence controls; report all native losses",
        ),
        public_training_labels=False,
        sealed_training_or_tuning=False,
        launch_authority="conditional existing host lease; never preempt priorities",
    )
    declaration["declaration_sha256"] = digest(declaration)
    plan = pilot.freeze_plan(dict(kind="selection", items=items, declaration=declaration, selective_policy=POLICY))
    return plan, declaration


if __name__ == "__main__":
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "tokenizer", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    tok = Tokenizer.from_file(str(a.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    plan, decl = prepare(json.loads(a.prior.read_text()), tok)
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "plan.json").write_text(json.dumps(plan, sort_keys=True) + "\n")
    (a.output / "preregistration.json").write_text(json.dumps(decl, sort_keys=True) + "\n")
    print(
        json.dumps(
            dict(
                plan_sha256=plan["plan_sha256"],
                declaration_sha256=decl["declaration_sha256"],
                prior_file_sha256=file_digest(a.prior),
                model_requests=0,
            )
        )
    )
