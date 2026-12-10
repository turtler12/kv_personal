"""Bind historical native controls and fresh mapped answers to frozen development membership."""

import argparse
import json
from pathlib import Path

from kvt_vllm.inkling_fixed_tail_quality import score
from kvt_vllm.inkling_pilot import check_plan
from scripts.inkling_official_inventory import read, save, sha


def native(root):
    p = read(root / "tail1024-plan.json")
    check_plan(p)
    frozen = read(root / "membership.json")
    assert frozen["official_overlap"] == 0 and not frozen["selected_using_answer_fields"]
    by_id = {r["uid"]: r for r in frozen["rows"]}
    assert len(by_id) == len(p["items"]) == 12
    rows = []
    checked = {}
    for j in p["items"]:
        uid = j["uid"]
        m = by_id[uid]
        item = next(i for i in p["quality"]["manifest"]["items"] if i["uid"] == uid)
        answers = {}
        for role, arm in (("mini", "small"), ("small", "big")):
            ref = m["native_controls"][f"native_{role}"]
            path = Path(ref["path"])
            if path not in checked:
                checked[path] = sha(path)
            assert checked[path] == ref["sha256"]
            supplied_score = None
            if path.suffix == ".jsonl":
                row = json.loads(path.read_text().splitlines()[ref["line"] - 1])
                assert row["uid"] == uid
                a = row["answers"][ref["arm"]]
                resp = a["raw_response"]
                assert a["score_status"] == "scored"
                supplied_score = a["score"]
            else:
                a = read(path)
                assert a["arm"] == arm and a["uid"] == uid
                resp = a["response"]
            assert a["status"] == "ok" and a["generation"] == j["generation"]
            assert resp["input_ids_sha256"] == m["input_ids_sha256"] == j["boundary"]["input_ids_sha256"]
            assert resp["served"]["revision"] == p["quality"]["config"]["arms"][arm]["revision"]
            scored = score(p, j, dict(response=resp), full_budget=True)
            assert scored["score_status"] == "scored", scored
            if supplied_score is not None:
                assert supplied_score == scored["score"]
            answers[role] = dict(response=resp, score=scored["score"], scoring=scored, evidence=ref)
        rows.append(
            dict(
                uid=uid,
                benchmark=item["eval_id"],
                question=item["question"],
                gold=item["gold"],
                context=item.get("context"),
                input_ids_sha256=m["input_ids_sha256"],
                generation=j["generation"],
                answers=answers,
            )
        )
    target = root / "native-controls.jsonl"
    target.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return dict(n=len(rows), native_controls_sha256=sha(target))


def joined(root, summary, output):
    p = read(root / "tail1024-plan.json")
    saved = read(summary)
    physical = read(summary.parent / "plan.json")
    check_plan(physical)
    from scripts.inkling_dev_decoder_queue import matched_evaluation

    if "prior_tail_plan_sha256" in physical:
        from scripts.inkling_fixed_span_development import fractional_tail

        assert physical["prior_tail_plan_sha256"] == p["plan_sha256"]
        rule = physical["repair_policy"]
        assert rule["keep_existing_tail"] is True
        p = fractional_tail(p, rule["numerator"], rule["denominator"])
    matched_evaluation(p, physical)
    assert saved["complete"] and len(saved["rows"]) == 12 and saved["plan_sha256"] == physical["plan_sha256"]
    by_uid = {j["uid"]: j for j in physical["items"]}
    base = {r["uid"]: r for r in map(json.loads, (root / "native-controls.jsonl").read_text().splitlines())}
    grouped = {}
    for r in saved["rows"]:
        q = base[r["uid"]]
        if "actual_input_ids" in r:
            from kvt_vllm.inkling_transfer import digest
            from scripts.inkling_native_tail_control import shorten

            job = by_uid[r["uid"]]
            full = saved["scope"] == "native Small complete original prompt"
            actual = job if full else shorten(job)[0]
            assert r["generation"] == q["generation"] and r["original_input_ids_sha256"] == q["input_ids_sha256"]
            assert r["actual_input_ids"] == actual["boundary"]["input_ids"]
            assert digest(r["actual_input_ids"]) == r["actual_input_ids_sha256"]
            name = "native-full" if full else "native-fixed-tail-only"
            control = dict(
                response=r["response"],
                score=r["scoring"]["score"],
                scoring=r["scoring"],
                original_source_input_ids_sha256=q["input_ids_sha256"],
                receiver_input_ids_sha256=r["actual_input_ids_sha256"],
            )
            flags = []
            if control["score"] != q["answers"]["small"]["score"]:
                flags.append("control and historical native Small scores differ")
            if control["response"]["truncated"]:
                flags.append("control reached answer cap")
            grouped.setdefault(name, []).append({**q, "answers": {**q["answers"], "control": control}, "flags": flags})
            continue
        a = r["response"]
        job = by_uid[r["uid"]]
        assert a["actual_input_ids_sha256"] == job["boundary"]["input_ids_sha256"] == a["original_input_ids_sha256"]
        assert job.get("original_input_ids_sha256", a["actual_input_ids_sha256"]) == q["input_ids_sha256"]
        assert a["generation"] == q["generation"] and r["full_budget"]
        pred = dict(
            response=a["response"],
            score=r["scoring"]["score"],
            scoring=r["scoring"],
            response_sha256=r["response_sha256"],
            variant_sha256=r["variant_sha256"],
            receiver_input_ids_sha256=a["actual_input_ids_sha256"],
            original_source_input_ids_sha256=q["input_ids_sha256"],
            receiver_prefix_length=job["prefix_length"],
            compressed_positions="compact_memory_route" in physical,
        )
        native = q["answers"]["small"]
        flags = []
        if native["score"] != pred["score"]:
            flags.append("transfer gain" if pred["score"] > native["score"] else "transfer loss")
        if pred["response"]["truncated"]:
            flags.append("transfer reached answer cap")
        if pred["score"] != q["answers"]["mini"]["score"]:
            flags.append("different Mini and transfer scores")
        grouped.setdefault(r["variant"], []).append({**q, "answers": {**q["answers"], "mapped": pred}, "flags": flags})
    for name, rows in grouped.items():
        assert len(rows) == 12 and {r["uid"] for r in rows} == set(base)
        dest = output / name
        dest.mkdir(exist_ok=False, parents=True)
        path = dest / "paired.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        save(
            dest / "index.json",
            dict(
                n=12, inputs_sha256=sha(root / "membership.json"), paired_sha256=sha(path), summary_sha256=sha(summary)
            ),
        )
    return list(grouped)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--root", type=Path, required=True)
    arg.add_argument("--summary", type=Path)
    arg.add_argument("--output", type=Path)
    a = arg.parse_args()
    print(json.dumps(joined(a.root, a.summary, a.output) if a.summary else native(a.root)))
