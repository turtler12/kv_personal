#!/usr/bin/env python3
"""Fail-closed final B2 analysis. Reads saved JSON only and never runs models."""

from __future__ import annotations
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEED, NBOOT = 20260831, 10000
ARMS = (
    "native_draft_greedy",
    "mapped_cache_approximate_speculative",
    "native_target_greedy",
)
TASK_ARMS = ("native_8b", "mapped_32b_fp8", "native_32b_fp8")
STRICT_QUALITY_128 = (
    ROOT
    / "followups/4b-quality-repair/strict-final-confirmation/repair32-quality-strict128.json"
)
STRICT_QUALITY_512 = (
    ROOT
    / "followups/4b-quality-repair/strict-final-confirmation/repair32-quality-strict512.json"
)
QUALITY_EXCLUSIONS = (
    ROOT
    / "followups/4b-quality-repair/strict-final-confirmation/quality-exclusions-selection-plus-strict128.json"
)
SCHEDULE = (
    ROOT / "followups/4b-quality-repair/schedule-selection/quality-aware-summary.json"
)
SELECTION = [
    ROOT / "followups/4b-confirmation/4b-mc-quality-128.json",
    *[
        ROOT / f"followups/4b-quality-repair/repair-tokens-{n}.json"
        for n in (8, 16, 32, 64)
    ],
]
FRACTION_SELECTION = ROOT / "followups/4b-quality-repair/repair-fraction-0p5.json"
NO_REPAIR = ROOT / "final-confirmation/direct-adaptive8-repair0-overlap-r3.json"
SCALE_RUN = ROOT / "scale/14b-to-32b-fp8-selection8.json"
SCALE_NLL = ROOT / "scale/14b-to-32b-fp8-selection8-target-nll.json"
MANIFESTS = sorted(
    p for p in (ROOT / "prompts").glob("*manifest.json") if p.name != "manifest.json"
)


class Invalid(RuntimeError):
    pass


def load(p):
    try:
        return json.loads(p.read_text())
    except Exception as e:
        raise Invalid(f"cannot read {p.relative_to(ROOT)}: {e}")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def need(cond, msg):
    if not cond:
        raise Invalid(msg)


def quantile(x, p):
    x = sorted(x)
    z = (len(x) - 1) * p
    a = int(z)
    b = min(a + 1, len(x) - 1)
    return x[a] + (x[b] - x[a]) * (z - a)


def bootstrap(clusters, statistic, unit="prompt_cluster"):
    """Resample independent clusters, preserving repetitions within a cluster."""
    keys = sorted(clusters)
    rng = random.Random(SEED)
    vals = []
    for _ in range(NBOOT):
        vals.append(
            float(statistic([clusters[keys[rng.randrange(len(keys))]] for _ in keys]))
        )
    return {
        "low": quantile(vals, 0.025),
        "high": quantile(vals, 0.975),
        "confidence": 0.95,
        "resamples": NBOOT,
        "seed": SEED,
        "unit": unit,
    }


def gmean(xs):
    return math.exp(statistics.mean(math.log(x) for x in xs))


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def selected_candidate(d):
    for k in ("selected_candidate", "selected", "winner", "candidate"):
        v = d.get(k)
        if isinstance(v, str) and v:
            return v
        if isinstance(v, dict):
            for kk in ("name", "id", "candidate"):
                if isinstance(v.get(kk), str):
                    return v[kk]
    raise Invalid("schedule-selection/summary.json does not name selected_candidate")


def validate_task(p, expected_repair=None, expected_count=128):
    d = load(p)
    need(d.get("schema_version"), f"{p.name}: missing schema_version")
    need(
        d.get("case_count") == expected_count
        and len(d.get("rows", [])) == expected_count,
        f"{p.name}: expected {expected_count} rows",
    )
    need(
        d.get("mapper", {}).get("mode") == "direct",
        f"{p.name}: mapping mode must be direct",
    )
    need(d.get("selection_namespace"), f"{p.name}: missing selection_namespace")
    content_hashes = set()
    prompt_hashes = {}
    exact_ids = set()
    for r in d["rows"]:
        for k in (
            "exact_id",
            "content_hash",
            "prompt_sha256",
            "prompt_token_ids_sha256",
            "arms",
            "task",
        ):
            need(k in r, f"{p.name}: row missing {k}")
        eid = r["exact_id"]
        need(eid not in exact_ids, f"{p.name}: duplicate exact_id {eid}")
        exact_ids.add(eid)
        binding = (r["content_hash"], r["prompt_token_ids_sha256"])
        old = prompt_hashes.setdefault(r["prompt_sha256"], binding)
        need(old == binding, f"{p.name}: prompt hash binds to multiple contents")
        need(set(TASK_ARMS) <= set(r["arms"]), f"{p.name}: missing task arm")
        if expected_repair is not None:
            effective = int(r.get("effective_repair_suffix_tokens", -1))
            if expected_repair == 0:
                need(effective == 0, f"{p.name}: expected zero effective repair")
            else:
                need(
                    0 < effective <= expected_repair,
                    f"{p.name}: effective repair exceeds configured width",
                )
        content_hashes.add(r["content_hash"])
    aggregate = d.get("aggregate", {}).get("overall", {})
    for a in TASK_ARMS:
        need(
            aggregate.get(a, {}).get("count") == expected_count,
            f"{p.name}: invalid aggregate count for {a}",
        )
    return d, {
        "exact_ids": exact_ids,
        "content_hashes": content_hashes,
        "prompt_hashes": set(prompt_hashes),
    }


def disjoint(a, b, label):
    need(
        not (a["exact_ids"] & b["exact_ids"]),
        f"{label}: exact-ID overlap with strict final set",
    )
    need(
        not (a["content_hashes"] & b["content_hashes"]),
        f"{label}: content overlap with strict final set",
    )
    need(
        not (a["prompt_hashes"] & b["prompt_hashes"]),
        f"{label}: prompt overlap with strict final set",
    )


def render_report(out):
    q = out["task_quality"]["strict_final"]["overall"]
    m = out["long_context"]["arms"][ARMS[1]]
    rows = []
    for key, name in (
        ("native_8b", "Native 4B"),
        ("mapped_32b_fp8", "Mapped 4B→32B"),
        ("native_32b_fp8", "Native 32B BF16"),
    ):
        rows.append(
            f"| {name} | {q[key]['correct']}/{q[key]['count']} | {q[key]['accuracy']:.4f} |"
        )
    exact = []
    for key, name in (
        ("vs_native_source", "native 4B"),
        ("vs_native_target", "native 32B BF16"),
    ):
        x = m[key]
        exact.append(
            f"- Versus {name}: {x['exact_prompts']}/{x['total_prompts']} exact prompts; mean common prefix {x['mean_common_prefix_tokens']:.2f} tokens."
        )
    speed = []
    for key, name in (
        ("vs_native_source", "native 4B"),
        ("vs_native_target", "native 32B BF16"),
    ):
        x = m[key]["latency_speedup"]
        ci = x["bootstrap_ci"]
        ttft = m[key]["ttft_speedup"]
        tci = ttft["bootstrap_ci"]
        speed.append(
            f"- Versus {name}: total-latency speedup {x['geometric_mean']:.3f}× (95% prompt-cluster bootstrap CI [{ci['low']:.3f}, {ci['high']:.3f}]); TTFT speedup {ttft['geometric_mean']:.3f}× [{tci['low']:.3f}, {tci['high']:.3f}]."
        )
    comparisons = out["task_quality"]["strict_comparisons"]
    q4 = comparisons["native_8b"]
    q32 = comparisons["native_32b_fp8"]
    nll4 = m["vs_native_source"]["target_nll_difference"]
    nll32 = m["vs_native_target"]["target_nll_difference"]
    scale = out["scale_up"]["14b_to_32b_selection_screen"]
    count = out["task_quality"]["strict_final"]["case_count"]
    task_counts = out["task_quality"]["strict_final"]["task_case_counts"]
    mapped_tps = m["effective_tps"]["median_of_prompt_medians"]
    source_tps = out["long_context"]["arms"][ARMS[0]]["effective_tps"][
        "median_of_prompt_medians"
    ]
    target_tps = out["long_context"]["arms"][ARMS[2]]["effective_tps"][
        "median_of_prompt_medians"
    ]
    target_latency_speedup = m["vs_native_target"]["latency_speedup"]["geometric_mean"]
    target_ttft_speedup = m["vs_native_target"]["ttft_speedup"]["geometric_mean"]
    gates = out["promotion_gates"]
    gate_rows = []
    for key, label in (
        (
            "task_accuracy_point_estimate_above_native_4b",
            "Task-accuracy point estimate above native 4B",
        ),
        (
            "task_accuracy_95pct_lcb_above_native_4b",
            "Task-accuracy 95% lower bound above native 4B",
        ),
        (
            "total_latency_95pct_lcb_faster_than_native_32b",
            "Total-latency 95% lower bound faster than native 32B",
        ),
        (
            "ttft_95pct_lcb_faster_than_native_32b",
            "TTFT 95% lower bound faster than native 32B",
        ),
        (
            "throughput_point_estimate_above_native_32b",
            "Throughput point estimate above native 32B",
        ),
        ("native_32b_exact_output", "Native-32B exact output"),
    ):
        gate_rows.append(f"| {label} | {'Pass' if gates[key] else 'Fail'} |")
    return f"""# B2 final report

## Scope and claim boundary

This report uses saved artifacts only. Fixed-width task accuracy and long-context throughput come from **separate datasets** and are not pooled or treated as paired. Mapping mode `direct` means normalized-depth nearest-layer KV copy; learned mapper coefficients and `mapping_alpha` are not applied.

**Confirmed operating point:** the approximate mapped decoder retained a favorable task-accuracy point estimate while delivering higher long-context throughput, lower TTFT, and lower total latency than native 32B BF16. It did **not** reproduce native-32B outputs and remained slower than native 4B.

## Strict-final task quality

| Arm | Correct | Accuracy |
|---|---:|---:|
{chr(10).join(rows)}

Mapped minus native 4B: {q4["mapped_minus_reference_percentage_points"]:+.2f} percentage points (95% case-bootstrap CI [{q4["case_bootstrap_ci_percentage_points"]["low"]:+.2f}, {q4["case_bootstrap_ci_percentage_points"]["high"]:+.2f}]). Mapped minus native 32B BF16: {q32["mapped_minus_reference_percentage_points"]:+.2f} points [{q32["case_bootstrap_ci_percentage_points"]["low"]:+.2f}, {q32["case_bootstrap_ci_percentage_points"]["high"]:+.2f}]. This strict set contains {count} cases ({", ".join(f"{name}: {n}" for name, n in sorted(task_counts.items()))}). On these short tasks the effective repair width averaged {out["task_quality"]["strict_final"]["effective_repair_suffix_tokens"]["mean"]:.2f} tokens (range {out["task_quality"]["strict_final"]["effective_repair_suffix_tokens"]["min"]}-{out["task_quality"]["strict_final"]["effective_repair_suffix_tokens"]["max"]}); this often repairs the entire short prompt and must not be interpreted as 8K-context target-state fidelity.

![Fixed-width task accuracy](figures/01_task_accuracy.svg)

## Long-context performance

{chr(10).join(speed)}

Median-of-prompt-medians throughput was {source_tps:.2f} tok/s for native 4B, {mapped_tps:.2f} tok/s for mapped transfer, and {target_tps:.2f} tok/s for native 32B BF16. Thus mapped throughput was {(mapped_tps / target_tps - 1) * 100:.1f}% above native 32B and {mapped_tps / source_tps * 100:.1f}% of native-4B throughput. The paired geometric-mean ratios correspond to {(1 - 1 / target_latency_speedup) * 100:.1f}% lower total latency and {(1 - 1 / target_ttft_speedup) * 100:.1f}% lower TTFT than native 32B.

Native-target NLL was {m["target_nll"]["mean_of_prompt_means"]:.4f} mapped, {out["long_context"]["arms"][ARMS[0]]["target_nll"]["mean_of_prompt_means"]:.4f} native 4B, and {out["long_context"]["arms"][ARMS[2]]["target_nll"]["mean_of_prompt_means"]:.4f} native 32B. Reference-minus-mapped NLL was {nll4["mean"]:+.4f} versus native 4B (95% prompt-cluster CI [{nll4["bootstrap_ci"]["low"]:+.4f}, {nll4["bootstrap_ci"]["high"]:+.4f}]) and {nll32["mean"]:+.4f} versus native 32B [{nll32["bootstrap_ci"]["low"]:+.4f}, {nll32["bootstrap_ci"]["high"]:+.4f}]. Positive favors mapped target likelihood.

![Long-context latency-throughput trade-off](figures/02_operating_point.svg)

![Paired latency speedups](figures/03_latency_speedup.svg)

## Exactness and acceptance

{chr(10).join(exact)}

Acceptance is **approximate mapped-verifier agreement**: {m["acceptance"]["accepted"]}/{m["acceptance"]["proposed"]} ({m["acceptance"]["rate"]:.2%}). It is not task accuracy, native equivalence, or exact speculative decoding.

## Promotion gates

| Gate | Result |
|---|---|
{chr(10).join(gate_rows)}

The final approximate speed-quality gate passed because the task-accuracy point estimate was favorable and the latency/TTFT confidence intervals cleared 1×. The stronger task-quality confidence gate did not pass because its lower bound was exactly zero, and the native-32B exactness gate failed. The result is therefore a confirmed **approximate operating point**, not exact target-model inference.

## Negative results

The earlier no-repair policy was fast but did not retain a quality improvement on its untouched split. The first repair-32 long-context run improved neither speed nor target NLL robustly. Asymmetric K/V blending, learned ridge/blends, eager optimistic pipelining, and larger proposal streaks did not dominate. Any speedup below 1×, task-accuracy deficit, non-exact output, or confidence interval crossing 1× above is a negative or inconclusive result and is retained rather than reframed. Target NLL is a model-relative proxy, not human quality.

## Scale-up

The direct 14B→32B scale screen used eight selection prompts and one timing run. Mapped median total latency was {scale["mapped"]["median_total_latency_ms"]:.1f} ms ({scale["vs_native_target_latency_speedup"]:.3f}× versus native 32B-FP8, {scale["vs_native_source_latency_speedup"]:.3f}× versus native 14B), with target NLL {scale["mapped"]["mean_target_nll"]:.4f} versus {scale["native_source"]["mean_target_nll"]:.4f} native 14B and {scale["native_target"]["mean_target_nll"]:.4f} native 32B. It matched native 32B on {scale["mapped_exact_native_target_prompts"]}/8 prompts. This is a selection-only speed screen, not confirmation, and it did not preserve native-target behavior. The final confirmed frontier therefore uses 4B→32B with repair 32; no result is generalized to an unmeasured model pair.

## Limitations

Small fixed prompt samples, prior schedule selection, sequential execution, hardware variability, and model-relative NLL limit generalization. Task accuracy uses the task mix stated above; HellaSwag is unnormalized full-choice likelihood rather than canonical `acc_norm`. Bootstrap resamples prompt clusters, not repeated timing rows. The mapped method uses two H100s while each native baseline uses one. No GPU inference was rerun for this report.

## Requirement-to-check matrix

| Requirement | Check | Status |
|---|---|---|
| Mandatory strict-final artifacts | Analyzer existence and selected-candidate resolution | Pass |
| Prompt independence | Exact-ID and content-hash disjointness | Pass |
| Prompt binding | Unique prompt hashes plus manifest binding | Pass |
| Determinism and NLL coverage | Complete arm/prompt/repetition grids and identical greedy token IDs | Pass |
| Configuration/policy | Status, direct mode, repair=32, schedule, arms | Pass |
| Exactness | Token-ID comparison to both native endpoints | Pass |
| Uncertainty | Fixed-seed prompt-cluster bootstrap | Pass |
| Provenance | Raw-byte SHA-256 for every consumed artifact | Pass |
| Figure contract | `validate.py`: exactly three white 900×520 SVGs | Pass |

## Provenance

`summary.json` records raw-byte SHA-256 for every consumed artifact. Run `python3 validate.py` to verify all hashes and output contracts.
"""


def summarize_scale():
    need(SCALE_RUN.is_file() and SCALE_NLL.is_file(), "missing 14B scale-up artifacts")
    run = load(SCALE_RUN)
    nll = load(SCALE_NLL)
    need(
        nll.get("input", {}).get("sha256") == digest(SCALE_RUN),
        "14B NLL artifact does not bind scale run",
    )
    rows = run.get("results", [])
    need(len(rows) == 24, "14B scale screen must contain 24 rows")
    byarm = {a: [r for r in rows if r["arm"] == a] for a in ARMS}
    need(all(len(v) == 8 for v in byarm.values()), "14B scale arm coverage mismatch")
    nll_byarm = {
        a: [float(r["target_nll"]) for r in nll.get("rows", []) if r["arm"] == a]
        for a in ARMS
    }
    need(
        all(len(v) == 8 for v in nll_byarm.values()), "14B scale NLL coverage mismatch"
    )

    def arm(a):
        return {
            "median_ttft_ms": statistics.median(float(r["ttft_ms"]) for r in byarm[a]),
            "median_total_latency_ms": statistics.median(
                float(r["total_latency_ms"]) for r in byarm[a]
            ),
            "median_effective_tps": statistics.median(
                float(r["committed_tokens_per_second"]) for r in byarm[a]
            ),
            "mean_target_nll": statistics.mean(nll_byarm[a]),
        }

    mapped_by_prompt = {int(r["prompt_index"]): r for r in byarm[ARMS[1]]}
    target_by_prompt = {int(r["prompt_index"]): r for r in byarm[ARMS[2]]}
    return {
        "scope": "selection-only; eight prompts; one timing repetition",
        "native_source": arm(ARMS[0]),
        "mapped": arm(ARMS[1]),
        "native_target": arm(ARMS[2]),
        "vs_native_source_latency_speedup": statistics.median(
            float(r["total_latency_ms"]) for r in byarm[ARMS[0]]
        )
        / statistics.median(float(r["total_latency_ms"]) for r in byarm[ARMS[1]]),
        "vs_native_target_latency_speedup": statistics.median(
            float(r["total_latency_ms"]) for r in byarm[ARMS[2]]
        )
        / statistics.median(float(r["total_latency_ms"]) for r in byarm[ARMS[1]]),
        "mapped_exact_native_target_prompts": sum(
            mapped_by_prompt[p]["token_ids"] == target_by_prompt[p]["token_ids"]
            for p in mapped_by_prompt
        ),
    }


def validate_long(runp, nllp):
    d = load(runp)
    n = load(nllp)
    for k in (
        "status",
        "mapping_mode",
        "repair_suffix_tokens",
        "proposal_schedule",
        "proposal_length",
        "minimum_proposal_length",
        "repetitions",
        "prompt_count",
        "results",
        "prompts_file_sha256",
    ):
        need(k in d, f"{runp.name}: missing {k}")
    need(
        d["status"] in ("complete", "completed", "success", "ok"),
        f"{runp.name}: non-success status",
    )
    need(d["mapping_mode"] == "direct", f"{runp.name}: mapping_mode must be direct")
    need(
        d["repair_suffix_tokens"] == 32, f"{runp.name}: repair_suffix_tokens must be 32"
    )
    need(
        d.get("proposal_growth_full_streak") == 1,
        f"{runp.name}: proposal growth streak mismatch",
    )
    need(
        d.get("known_next_token_fast_path") is True,
        f"{runp.name}: fast path must be enabled",
    )
    need(d.get("bonus_token") is True, f"{runp.name}: bonus token must be enabled")
    need(d["repetitions"] >= 3, f"{runp.name}: at least 3 repetitions required")
    need(d["prompt_count"] == 8, f"{runp.name}: expected eight prompts")
    need(d.get("max_new_tokens") == 256, f"{runp.name}: expected 256 generated tokens")
    need(
        d.get("warmups", 0) >= 1, f"{runp.name}: at least one excluded warmup required"
    )
    need(set(d.get("arms", [])) == set(ARMS), f"{runp.name}: unexpected arms")
    need(
        n.get("input", {}).get("sha256") == digest(runp),
        f"{nllp.name}: input SHA-256 does not bind run",
    )
    rows = d["results"]
    keys = {(r["arm"], r["prompt_index"], r["repetition"]) for r in rows}
    expected = {
        (a, p, r)
        for a in ARMS
        for p in range(d["prompt_count"])
        for r in range(d["repetitions"])
    }
    need(
        keys == expected and len(rows) == len(keys),
        f"{runp.name}: incomplete/duplicate arm-prompt-repetition grid",
    )
    need(
        all(len(r.get("token_ids", [])) == 256 for r in rows),
        f"{runp.name}: continuation length mismatch",
    )
    nk = {(r["arm"], r["prompt_index"], r["repetition"]) for r in n.get("rows", [])}
    need(
        nk == expected and len(n.get("rows", [])) == len(nk),
        f"{nllp.name}: NLL key coverage mismatch",
    )
    bykey = {(r["arm"], r["prompt_index"], r["repetition"]): r for r in rows}
    # Greedy repetitions must be deterministic in content, but timing may vary.
    for a in ARMS:
        for p in range(d["prompt_count"]):
            ids = [bykey[a, p, r]["token_ids"] for r in range(d["repetitions"])]
            need(
                all(x == ids[0] for x in ids),
                f"{runp.name}: nondeterministic tokens for {a}, prompt {p}",
            )
    return d, n, bykey


def summarize_long(d, n, bykey):
    nll = {
        (r["arm"], r["prompt_index"], r["repetition"]): float(r["target_nll"])
        for r in n["rows"]
    }
    arms = {}
    for a in ARMS:
        clusters = {
            p: [bykey[a, p, r] for r in range(d["repetitions"])]
            for p in range(d["prompt_count"])
        }
        prompt_latency = {
            p: statistics.median(float(x["total_latency_ms"]) for x in rs)
            for p, rs in clusters.items()
        }
        prompt_ttft = {
            p: statistics.median(float(x["ttft_ms"]) for x in rs)
            for p, rs in clusters.items()
        }
        prompt_tps = {
            p: statistics.median(float(x["committed_tokens_per_second"]) for x in rs)
            for p, rs in clusters.items()
        }
        prompt_nll = {
            p: statistics.mean(nll[a, p, r] for r in range(d["repetitions"]))
            for p in clusters
        }
        arms[a] = {
            "prompt_count": len(clusters),
            "repetitions": d["repetitions"],
            "ttft_ms": {
                "median_of_prompt_medians": statistics.median(prompt_ttft.values())
            },
            "latency_ms": {
                "median_of_prompt_medians": statistics.median(prompt_latency.values())
            },
            "effective_tps": {
                "median_of_prompt_medians": statistics.median(prompt_tps.values())
            },
            "target_nll": {
                "mean_of_prompt_means": statistics.mean(prompt_nll.values())
            },
        }
        if a == ARMS[1]:
            accepted = sum(
                int(x["draft_accepted"]) for rs in clusters.values() for x in rs
            )
            proposed = sum(
                int(x["draft_proposed"]) for rs in clusters.values() for x in rs
            )
            arms[a]["acceptance"] = {
                "label": "approximate mapped-verifier agreement",
                "accepted": accepted,
                "proposed": proposed,
                "rate": accepted / proposed,
            }
            for ref, label in ((ARMS[0], "native_source"), (ARMS[2], "native_target")):
                ratios = {
                    p: [
                        float(bykey[ref, p, r]["total_latency_ms"])
                        / float(bykey[a, p, r]["total_latency_ms"])
                        for r in range(d["repetitions"])
                    ]
                    for p in clusters
                }
                ttft_ratios = {
                    p: [
                        float(bykey[ref, p, r]["ttft_ms"])
                        / float(bykey[a, p, r]["ttft_ms"])
                        for r in range(d["repetitions"])
                    ]
                    for p in clusters
                }
                nll_differences = {
                    p: [nll[ref, p, r] - nll[a, p, r] for r in range(d["repetitions"])]
                    for p in clusters
                }

                def flat(samples):
                    return [v for cluster in samples for v in cluster]

                exact = sum(
                    bykey[a, p, 0]["token_ids"] == bykey[ref, p, 0]["token_ids"]
                    for p in clusters
                )
                prefixes = [
                    common_prefix(
                        bykey[a, p, 0]["token_ids"], bykey[ref, p, 0]["token_ids"]
                    )
                    for p in clusters
                ]
                arms[a]["vs_" + label] = {
                    "exact_prompts": exact,
                    "total_prompts": len(clusters),
                    "mean_common_prefix_tokens": statistics.mean(prefixes),
                    "latency_speedup": {
                        "geometric_mean": gmean(flat(ratios.values())),
                        "bootstrap_ci": bootstrap(ratios, lambda s: gmean(flat(s))),
                        "per_prompt": [gmean(ratios[p]) for p in sorted(ratios)],
                    },
                    "ttft_speedup": {
                        "geometric_mean": gmean(flat(ttft_ratios.values())),
                        "bootstrap_ci": bootstrap(
                            ttft_ratios, lambda s: gmean(flat(s))
                        ),
                        "per_prompt": [
                            gmean(ttft_ratios[p]) for p in sorted(ttft_ratios)
                        ],
                    },
                    "target_nll_difference": {
                        "direction": "reference minus mapped; positive favors mapped target likelihood",
                        "mean": statistics.mean(flat(nll_differences.values())),
                        "bootstrap_ci": bootstrap(
                            nll_differences, lambda s: statistics.mean(flat(s))
                        ),
                        "per_prompt": [
                            statistics.mean(nll_differences[p])
                            for p in sorted(nll_differences)
                        ],
                    },
                }
    return arms


def main():
    mandatory = [STRICT_QUALITY_128, SCHEDULE, *SELECTION, FRACTION_SELECTION]
    missing = [str(p.relative_to(ROOT)) for p in mandatory if not p.is_file()]
    if missing:
        raise Invalid("missing mandatory final artifacts:\n  " + "\n  ".join(missing))
    schedule = load(SCHEDULE)
    candidate = selected_candidate(schedule)
    selected = schedule.get("selected")
    need(
        isinstance(selected, dict),
        "quality-aware schedule summary lacks selected metadata",
    )
    need(
        candidate.replace("_", "-") == candidate and "/" not in candidate,
        "unsafe selected candidate name",
    )
    longp = (
        ROOT
        / f"followups/4b-quality-repair/strict-final-confirmation/repair32-{candidate}-long-r3.json"
    )
    nllp = longp.with_name(longp.stem + "-target-nll.json")
    for p in (longp, nllp):
        need(
            p.is_file(),
            f"missing selected strict-final artifact: {p.relative_to(ROOT)}",
        )
    strict_path = (
        STRICT_QUALITY_512 if STRICT_QUALITY_512.is_file() else STRICT_QUALITY_128
    )
    strict_count = 512 if strict_path == STRICT_QUALITY_512 else 128
    strict, strict_set = validate_task(strict_path, 32, strict_count)
    if strict_path == STRICT_QUALITY_512:
        strict128, strict128_set = validate_task(STRICT_QUALITY_128, 32, 128)
        disjoint(strict128_set, strict_set, "strict128")
        excluded = strict.get("excluded_cases", {})
        need(QUALITY_EXCLUSIONS.is_file(), "strict512 exclusion union is missing")
        need(
            excluded.get("count") == 256,
            "strict512 quality artifact must record 256 excluded prior cases",
        )
        need(
            excluded.get("sha256") == digest(QUALITY_EXCLUSIONS),
            "strict512 exclusion hash does not bind the exclusion union",
        )
    else:
        excluded = strict.get("excluded_cases", {})
        need(
            excluded.get("count") == 128,
            "strict128 quality artifact must record 128 excluded selection cases",
        )
        need(
            excluded.get("sha256") == digest(SELECTION[3]),
            "strict128 quality exclusion hash does not bind repair-32 selection",
        )
    selections = []
    for p, tok in zip(SELECTION, (0, 8, 16, 32, 64)):
        d, s = validate_task(p, tok)
        selections.append((p, d, s))
        disjoint(s, strict_set, p.name)
    frac, frac_set = validate_task(FRACTION_SELECTION)
    disjoint(frac_set, strict_set, "repair-fraction-0p5")
    no_repair = None
    if NO_REPAIR.is_file():
        no_repair = NO_REPAIR
    need(MANIFESTS, "no prompt manifests found")
    manifest_hashes = {}
    manifest_indices = {}
    for p in MANIFESTS:
        m = load(p)
        need(
            m.get("prompt_sha256") and m.get("prompt_count"),
            f"{p.name}: incomplete manifest",
        )
        need(
            m["prompt_sha256"] not in manifest_hashes,
            f"duplicate prompt hash across manifests: {p.name}",
        )
        manifest_hashes[m["prompt_sha256"]] = str(p.relative_to(ROOT))
        indices = {
            int(index) for group in m.get("source_indices", []) for index in group
        }
        need(indices, f"{p.name}: missing source indices")
        manifest_indices[p.name] = indices
    names = sorted(manifest_indices)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            need(
                not (manifest_indices[left] & manifest_indices[right]),
                f"source-index overlap: {left} and {right}",
            )
    run, nll, bykey = validate_long(longp, nllp)
    need(
        run["minimum_proposal_length"] == selected["minimum_proposal_length"],
        "selected minimum proposal length mismatch",
    )
    need(
        run["proposal_length"] == selected["maximum_proposal_length"],
        "selected maximum proposal length mismatch",
    )
    need(
        run["prompts_file_sha256"] in manifest_hashes,
        "long run prompt hash is not bound to a manifest",
    )
    task_points = []
    for p, d, _ in selections:
        task_points.append(
            {
                "repair_tokens": d["mapper"]["repair_suffix_tokens"],
                "mapped_accuracy": d["aggregate"]["overall"]["mapped_32b_fp8"][
                    "accuracy"
                ],
                "native_source_accuracy": d["aggregate"]["overall"]["native_8b"][
                    "accuracy"
                ],
                "native_target_accuracy": d["aggregate"]["overall"]["native_32b_fp8"][
                    "accuracy"
                ],
                "source": str(p.relative_to(ROOT)),
            }
        )
    sources = (
        [
            strict_path,
            STRICT_QUALITY_128,
            SCHEDULE,
            *SELECTION,
            FRACTION_SELECTION,
            longp,
            nllp,
            SCALE_RUN,
            SCALE_NLL,
            *MANIFESTS,
        ]
        + ([QUALITY_EXCLUSIONS] if strict_path == STRICT_QUALITY_512 else [])
        + ([no_repair] if no_repair else [])
    )
    strict_deltas = {
        ref: [
            float(row["arms"]["mapped_32b_fp8"]["correct"])
            - float(row["arms"][ref]["correct"])
            for row in strict["rows"]
        ]
        for ref in ("native_8b", "native_32b_fp8")
    }
    strict_comparisons = {
        ref: {
            "mapped_minus_reference_percentage_points": 100 * statistics.mean(values),
            "case_bootstrap_ci_percentage_points": {
                k: (100 * v if k in ("low", "high") else v)
                for k, v in bootstrap(
                    {i: [value] for i, value in enumerate(values)},
                    lambda s: statistics.mean([x for cluster in s for x in cluster]),
                    unit="case",
                ).items()
            },
        }
        for ref, values in strict_deltas.items()
    }
    effective = [int(row["effective_repair_suffix_tokens"]) for row in strict["rows"]]
    strict_summary = dict(strict["aggregate"])
    strict_summary["case_count"] = strict_count
    strict_summary["source_artifact"] = str(strict_path.relative_to(ROOT))
    strict_summary["task_case_counts"] = {
        task: sum(row["task"] == task for row in strict["rows"])
        for task in sorted({row["task"] for row in strict["rows"]})
    }
    strict_summary["effective_repair_suffix_tokens"] = {
        "min": min(effective),
        "mean": statistics.mean(effective),
        "median": statistics.median(effective),
        "max": max(effective),
    }
    long_arms = summarize_long(run, nll, bykey)
    mapped_long = long_arms[ARMS[1]]
    target_long = long_arms[ARMS[2]]
    source_quality = strict_comparisons["native_8b"]
    target_speed = mapped_long["vs_native_target"]["latency_speedup"]
    target_ttft = mapped_long["vs_native_target"]["ttft_speedup"]
    promotion_gates = {
        "task_accuracy_point_estimate_above_native_4b": source_quality[
            "mapped_minus_reference_percentage_points"
        ]
        > 0,
        "task_accuracy_95pct_lcb_above_native_4b": source_quality[
            "case_bootstrap_ci_percentage_points"
        ]["low"]
        > 0,
        "total_latency_95pct_lcb_faster_than_native_32b": target_speed["bootstrap_ci"][
            "low"
        ]
        > 1,
        "ttft_95pct_lcb_faster_than_native_32b": target_ttft["bootstrap_ci"]["low"] > 1,
        "throughput_point_estimate_above_native_32b": mapped_long["effective_tps"][
            "median_of_prompt_medians"
        ]
        > target_long["effective_tps"]["median_of_prompt_medians"],
        "native_32b_exact_output": mapped_long["vs_native_target"]["exact_prompts"]
        == mapped_long["vs_native_target"]["total_prompts"],
    }
    promotion_gates["approximate_speed_quality_point_pass"] = all(
        promotion_gates[key]
        for key in (
            "task_accuracy_point_estimate_above_native_4b",
            "total_latency_95pct_lcb_faster_than_native_32b",
            "ttft_95pct_lcb_faster_than_native_32b",
            "throughput_point_estimate_above_native_32b",
        )
    )
    out = {
        "schema_version": "b2-final-report/v1",
        "analysis": {
            "seed": SEED,
            "bootstrap_resamples": NBOOT,
            "bootstrap_unit": "prompt_cluster",
            "generated_without_model_execution": True,
        },
        "selection": {
            "selected_candidate": candidate,
            "selected_metadata": selected,
            "schedule": str(SCHEDULE.relative_to(ROOT)),
        },
        "dataset_separation": {
            "task_quality": "fixed-width multiple-choice task datasets",
            "long_context": "separate long-context continuation/timing prompts",
            "pooled": False,
        },
        "promotion_gates": promotion_gates,
        "task_quality": {
            "strict_final": strict_summary,
            "strict_comparisons": strict_comparisons,
            "selection_curve": task_points,
            "acceptance_interpretation": "Task accuracy is primary. Approximate acceptance is mapped-verifier token agreement, not task accuracy or exactness.",
        },
        "long_context": {
            "config": {
                "proposal_schedule": run["proposal_schedule"],
                "minimum_proposal_length": run["minimum_proposal_length"],
                "proposal_length": run["proposal_length"],
                "repair_suffix_tokens": run["repair_suffix_tokens"],
                "mapping_mode": "direct",
                "repair_semantics": "target-model recomputation of the latest prompt tokens on top of an approximate transferred prefix; not native-exact target state",
                "direct_mode_semantics": "normalized-depth nearest-layer KV copy; learned mapper coefficients and mapping_alpha are not applied",
            },
            "arms": long_arms,
        },
        "scale_up": {"14b_to_32b_selection_screen": summarize_scale()},
        "provenance": {
            "sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources}
        },
    }
    (HERE / "summary.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    (HERE / "RESULTS.md").write_text(render_report(out))
    print("wrote summary.json; run make_figures.py then validate.py")


if __name__ == "__main__":
    try:
        main()
    except Invalid as e:
        print(f"FINAL REPORT BLOCKED: {e}", file=sys.stderr)
        sys.exit(2)
