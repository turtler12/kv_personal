import json
import math
import tarfile

import pytest

from scripts import inkling_logit_publish as p


def fixture(root, chosen=0.5):
    items = []
    for i in range(30):
        split = "fit" if i < 18 else "tune" if i < 24 else "excluded"
        items.append(
            dict(
                uid=str(i),
                prefix_length=44,
                boundary=dict(input_ids=list(range(80))),
                distillation=dict(
                    split=split,
                    teacher_ids=list(range(4160)),
                    continuation_extension=list(range(64)),
                    document_input_ids_sha256=f"doc{i}",
                    boundaries=[12288, 12352],
                ),
            )
        )
    plan = dict(
        items=items,
        declaration=dict(
            split={s: [j["uid"] for j in items if j["distillation"]["split"] == s] for s in ("fit", "tune", "excluded")}
        ),
    )
    plan["plan_sha256"] = p.digest(plan)
    report = dict(
        plan_sha256=plan["plan_sha256"],
        alpha=chosen,
        tune_accepted=True,
        excluded_improves=True,
        native_teacher_terminals=60,
        student_terminals=192,
    )
    teacherlogs = [math.log(0.004)] * 128
    for job in items:
        split = job["distillation"]["split"]
        scores = {}
        alphas = p.GATES if split == "fit" else (1.0, chosen)
        for b in (0, 1):
            common = dict(
                status="ok",
                terminal_count=1,
                uid=job["uid"],
                boundary=b,
                plan_sha256=plan["plan_sha256"],
                document_input_ids_sha256=job["distillation"]["document_input_ids_sha256"],
                original_terminal_offset=12288 + b * 64,
                token_ids=list(range(128)),
            )
            ids = job["distillation"]["teacher_ids"][: 4096 + b * 64]
            teacher = dict(
                common,
                role="teacher",
                actual_input_ids=ids,
                actual_input_ids_sha256=p.digest(ids),
                logprobs=teacherlogs,
            )
            path = root / "logits/teacher" / f"{job['uid']}-{b}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            p.save(path, teacher)
            for a in alphas:
                ids = job["boundary"]["input_ids"] + (list(range(64)) if b else [])
                logs = [math.log(0.004 if a == chosen else 0.002)] * 128
                score = p.kl(teacherlogs, logs)
                scores[str(a)] = score
                receipts = [
                    dict(
                        rank=r,
                        prefill_complete=True,
                        prefix_length=44,
                        prompt_length=len(ids),
                        prefix_sha256=p.digest(ids[:44]),
                        native_tokens_expected=len(ids) - 44,
                        native_tokens_scheduled=len(ids) - 44,
                        native_tokens_observed=len(ids) - 44,
                    )
                    for r in range(8)
                ]
                row = dict(
                    common,
                    role="student",
                    alpha=a,
                    actual_input_ids=ids,
                    actual_input_ids_sha256=p.digest(ids),
                    logprobs=logs,
                    requested_logprob_token_ids=list(range(128)),
                    kl=score,
                    load_receipts=receipts,
                )
                path = root / "logits/student" / f"{job['uid']}-{b}-{a}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                p.save(path, row)
        report.setdefault(split, dict(documents=[], means=scores))["documents"].append(dict(uid=job["uid"], kl=scores))
    p.save(root / "plan.json", plan)
    p.save(root / "report.json", report)
    p.save(root / "adapter.json", dict(plan_sha256=plan["plan_sha256"], alpha=chosen, eligible=chosen != 0))
    p.save(root / "frozen-fit-choice.json", dict(alpha=chosen))
    p.save(root / "frozen-tune-decision.json", dict(alpha=chosen, accepted=True))
    return plan["plan_sha256"]


def test_recomputes_real_support_scores_and_exact_counts(tmp_path):
    pin = fixture(tmp_path)
    result = p.audit(tmp_path, pin)
    assert result["eligible"] and result["student_terminals"] == 192
    assert result["native_teacher_terminals"] == 60


@pytest.mark.parametrize("change", ["support", "position", "suffix", "kl", "count", "extra"])
def test_rejects_corrupt_evidence(tmp_path, change):
    pin = fixture(tmp_path)
    path = next((tmp_path / "logits/student").glob("*.json"))
    row = json.loads(path.read_text())
    if change == "support":
        row["requested_logprob_token_ids"][-1] = 999
    elif change == "position":
        row["original_terminal_offset"] += 1
    elif change == "suffix":
        row["load_receipts"][0]["native_tokens_observed"] -= 1
    elif change == "kl":
        row["kl"] += 0.1
    elif change == "count":
        path.unlink()
    else:
        p.save(path.with_name("duplicate.json"), row)
    if change not in ("count", "extra"):
        p.save(path, row)
    with pytest.raises(ValueError):
        p.audit(tmp_path, pin)


def test_zero_gate_is_not_answer_eligible(tmp_path):
    pin = fixture(tmp_path, 0.0)
    result = p.audit(tmp_path, pin)
    assert result["excluded_improves"] and not result["eligible"]


def test_archive_omits_tensors_and_publishes_receipt_last(tmp_path, monkeypatch):
    run, output = tmp_path / "run", tmp_path / "published"
    root = run / "results"
    root.mkdir(parents=True)
    pin = fixture(root)
    for name in (
        "engine.json",
        "assets/manifest.json",
        "recovery-mirror24/deployment.json",
        "recovery-mirror24/prior/owned-container.json",
        "mirror24-recovery-code.tar.gz",
    ):
        path = run / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    (root / "secret.pt").write_bytes(b"tensor")
    (root / "partial.tmp").write_bytes(b"partial")
    real = p.audit
    monkeypatch.setattr(p, "audit", lambda root: real(root, pin))
    calls = []
    monkeypatch.setattr(p, "copy_verified", lambda local, remote: calls.append(remote))
    receipt = p.publish(run, output)
    assert receipt["audit"]["eligible"] and calls[-1].endswith("verified.json")
    with tarfile.open(output / "evidence.tar.gz") as archive:
        assert not any(n.endswith((".pt", ".tmp")) for n in archive.getnames())
    p.publish(run, output)  # resumes only the same evidence
    (root / "adapter.json").write_text((root / "adapter.json").read_text() + " ")
    with pytest.raises(ValueError, match="archive changed"):
        p.publish(run, output)
