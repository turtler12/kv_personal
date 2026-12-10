"""Compare two completed transfer recipes on identical official prompts and native generations."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_inventory import save
from scripts.inkling_official_report import metrics


def panel(path, task):
    out = {}
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            if r["dataset"] == task:
                assert r["uid"] not in out
                out[r["uid"]] = r
    assert len(out) == 100
    return out


def compare(one, two, task):
    assert one.keys() == two.keys()
    scores = defaultdict(list)
    ncap = Counter()
    lengths = defaultdict(list)
    paired = []
    trials = []
    counts = Counter()
    native_fields = (
        "input_ids_sha256",
        "score",
        "generation",
        "finish",
        "gen_tokens",
        "model_revision",
        "raw_output_ids",
        "answer_raw",
    )
    for uid in sorted(one):
        a, b = one[uid], two[uid]
        assert all(
            a[k] == b[k]
            for k in ("uid", "dataset", "doc", "question", "gold", "original_input_ids_sha256", "partition")
        )
        for arm in ("small", "big"):
            assert all(a["answers"][arm][k] == b["answers"][arm][k] for k in native_fields), (uid, arm)
        arms = dict(
            mini=a["answers"]["small"],
            small=a["answers"]["big"],
            first=a["answers"]["mapped"],
            second=b["answers"]["mapped"],
        )
        assert all(x["generation"] == arms["small"]["generation"] for x in arms.values())
        assert all(x["scorer_version"] == arms["small"]["scorer_version"] for x in arms.values())
        for name, x in arms.items():
            scores[name].append(x["score"])
            lengths[name].append(x["gen_tokens"])
            ncap[name] += x["finish"] == "length"
        da, db = arms["first"]["score"], arms["second"]["score"]
        flag = "second wins" if db > da else "first wins" if da > db else "equal score"
        counts[flag] += 1
        trials.append(
            dict(
                dataset=task,
                doc=a["doc"],
                answers={"small": arms["mini"], "big": arms["first"], "mapped": arms["second"]},
            )
        )
        paired.append(
            dict(
                uid=uid,
                doc=a["doc"],
                scores={k: x["score"] for k, x in arms.items()},
                output_tokens={k: x["gen_tokens"] for k, x in arms.items()},
                flags=[flag],
                capped=[k for k, x in arms.items() if x["finish"] == "length"],
            )
        )
    delta = metrics(trials)[task]["delta"]
    return dict(
        n=len(paired),
        distinct_documents=len({x["doc"] for x in paired}),
        first=next(iter(one.values()))["candidate_id"],
        second=next(iter(two.values()))["candidate_id"],
        means={k: mean(v) for k, v in scores.items()},
        median_tokens={k: median(v) for k, v in lengths.items()},
        caps=dict(ncap),
        counts=dict(counts),
        paired_second_minus_first=delta,
        first_panel_sha256=digest([one[k] for k in sorted(one)]),
        second_panel_sha256=digest([two[k] for k in sorted(two)]),
        scope="Complete serving recipes; same frozen original prompt, original native output tokens, budget and scorer. Confidence interval resamples documents.",
        rows=paired,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("first", "second", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--task", default="quality_chat@off")
    a = p.parse_args()
    d = compare(panel(a.first, a.task), panel(a.second, a.task), a.task)
    save(a.output, d)
    print({k: v for k, v in d.items() if k not in ("rows", "scope")})
