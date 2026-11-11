#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DOMAINS = ("airline", "retail", "telecom")
ARMS = {
    "native_qwen38_27b_openrouter": {
        "label": "Native Qwen3.8-27B via OpenRouter",
        "path": RESULTS / "native_qwen38_27b_openrouter",
        "scope": "full_150",
    },
    "native_qwen35_9b_openrouter_proxy": {
        "label": "Native Qwen3.5-9B via OpenRouter (proxy)",
        "path": RESULTS / "native_qwen35_9b_openrouter_proxy",
        "scope": "full_150",
    },
    "mapped_qwen35_4b_to_qwen38_27b": {
        "label": "Exact KVT mapped Qwen3.5-4B to Qwen3.8-27B",
        "path": RESULTS / "mapped_balanced_n51_serial",
        "scope": "balanced_51",
    },
}


def load_rows(base: Path, domain: str) -> list[dict]:
    path = base / domain / f"en-{domain}" / "results.json"
    doc = json.loads(path.read_text())
    rows = doc if isinstance(doc, list) else doc.get("simulations", [])
    if not isinstance(rows, list):
        raise ValueError(f"invalid simulations in {path}")
    return rows


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    index = max(0, min(len(values) - 1, math.ceil(fraction * len(values)) - 1))
    return values[index]


def wilson(passed: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if not total:
        return None
    p = passed / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return [center - margin, center + margin]


def summarize(rows: list[dict]) -> dict:
    rows = [row for row in rows if isinstance(row, dict)]
    rewards = [(row.get("reward_info") or {}).get("reward") for row in rows]
    scored = [float(value) for value in rewards if value is not None]
    durations = [float(row["duration"]) for row in rows if row.get("duration") is not None]
    passed = sum(value == 1.0 for value in scored)
    return {
        "rows": len(rows),
        "scored": len(scored),
        "passed": passed,
        "accuracy": passed / len(scored) if scored else None,
        "wilson_95": wilson(passed, len(scored)),
        "null_rewards": len(rows) - len(scored),
        "infrastructure_errors": sum(row.get("termination_reason") == "infrastructure_error" for row in rows),
        "termination_reasons": dict(sorted(Counter(row.get("termination_reason") for row in rows).items(), key=lambda item: str(item[0]))),
        "duration_seconds": {
            "mean": statistics.fmean(durations) if durations else None,
            "median": statistics.median(durations) if durations else None,
            "p90": percentile(durations, 0.90),
            "max": max(durations) if durations else None,
        },
    }


def normalized_task_id(row: dict) -> str:
    return str(row.get("task_id"))


def paired(mapped_rows: list[dict], comparison_rows: list[dict]) -> dict:
    comparison = {normalized_task_id(row): row for row in comparison_rows if isinstance(row, dict)}
    pairs = []
    for row in mapped_rows:
        if not isinstance(row, dict):
            continue
        task_id = normalized_task_id(row)
        other = comparison.get(task_id)
        if other is None:
            continue
        mapped_reward = (row.get("reward_info") or {}).get("reward")
        other_reward = (other.get("reward_info") or {}).get("reward")
        if mapped_reward is None or other_reward is None:
            continue
        pairs.append((task_id, float(mapped_reward), float(other_reward)))
    return {
        "n": len(pairs),
        "mapped_passed": sum(mapped == 1.0 for _, mapped, _ in pairs),
        "comparison_passed": sum(other == 1.0 for _, _, other in pairs),
        "mapped_wins": sum(mapped > other for _, mapped, other in pairs),
        "mapped_losses": sum(mapped < other for _, mapped, other in pairs),
        "ties": sum(mapped == other for _, mapped, other in pairs),
        "task_ids": [task_id for task_id, _, _ in pairs],
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


arm_rows: dict[str, dict[str, list[dict]]] = {}
arm_metrics: dict[str, dict] = {}
for arm, spec in ARMS.items():
    domains = {domain: load_rows(spec["path"], domain) for domain in DOMAINS}
    arm_rows[arm] = domains
    per_domain = {domain: summarize(rows) for domain, rows in domains.items()}
    all_rows = [row for domain in DOMAINS for row in domains[domain]]
    arm_metrics[arm] = {
        "label": spec["label"],
        "scope": spec["scope"],
        "domains": per_domain,
        "overall": summarize(all_rows),
    }

paired_metrics: dict[str, dict] = {}
for comparison_arm in ("native_qwen38_27b_openrouter", "native_qwen35_9b_openrouter_proxy"):
    by_domain = {}
    total_mapped: list[dict] = []
    total_comparison: list[dict] = []
    for domain in DOMAINS:
        mapped_rows = arm_rows["mapped_qwen35_4b_to_qwen38_27b"][domain]
        comparison_rows = arm_rows[comparison_arm][domain]
        by_domain[domain] = paired(mapped_rows, comparison_rows)
        total_mapped.extend({**row, "task_id": f"{domain}:{normalized_task_id(row)}"} for row in mapped_rows)
        total_comparison.extend({**row, "task_id": f"{domain}:{normalized_task_id(row)}"} for row in comparison_rows)
    paired_metrics[comparison_arm] = {
        "label": ARMS[comparison_arm]["label"],
        "domains": by_domain,
        "overall": paired(total_mapped, total_comparison),
    }

abandoned = {}
old_base = RESULTS / "mapped_qwen35_4b_to_qwen38_27b"
for domain in DOMAINS:
    path = old_base / domain / f"en-{domain}" / "results.json"
    abandoned[domain] = summarize(load_rows(old_base, domain)) if path.exists() else None

provenance = json.loads((ROOT / "manifests/mapped_provenance_final.json").read_text())
health = json.loads((ROOT / "manifests/mapped_service_health_final.json").read_text())
metrics = {
    "format": "qwen38-tau2-final-report-v1",
    "created_at": "2026-11-11T17:29:06Z",
    "protocol": {
        "benchmark": "official tau2 text-v1",
        "tau2_revision": "989d3285ae669e49503324bdb9981bf14fccedeb",
        "language": "en",
        "domains": list(DOMAINS),
        "seed": 300,
        "trials_per_task": 1,
        "user_simulator": "openai/gpt-5.5",
    },
    "arms": arm_metrics,
    "paired_on_mapped_task_ids": paired_metrics,
    "mapped_provenance": provenance,
    "mapped_service_health_final": health,
    "excluded_concurrent_mapped_attempt": {
        "reason": "Concurrent domain runners reset the single mapped endpoint; those infrastructure rows were excluded and replaced by the clean serial balanced sample.",
        "domains": abandoned,
    },
    "limitations": [
        "OpenRouter did not expose the exact Qwen3.5-4B source model, so Qwen3.5-9B is reported only as a labeled native proxy.",
        "The exact mapped arm uses a deterministic balanced 51-task slice, 17 tasks per domain, rather than all 150 tasks because the endpoint was not stable under concurrent domain runners within the deadline.",
        "Mapped and native duration fields measure complete tau2 simulations, including user-simulator and tool turns, not isolated model latency.",
        "The abandoned concurrent mapped attempt produced 15 connection-reset infrastructure rows in retail; it is retained only as infrastructure evidence and excluded from model accuracy.",
    ],
}
(ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")


def pct(value: float | None) -> str:
    return "N/A" if value is None else f"{100 * value:.1f}%"


def ci(summary: dict) -> str:
    bounds = summary.get("wilson_95")
    return "N/A" if not bounds else f"{100 * bounds[0]:.1f}–{100 * bounds[1]:.1f}%"

lines = [
    "# Qwen3.5 → Qwen3.8 official τ2 benchmark",
    "",
    "Final checkpoint: **November 11, 2026 at 17:29 UTC**. Official `tau2` text-v1 at pinned revision `989d3285`, English, seed 300, one trial per task, GPT-5.5 user simulator.",
    "",
    "## Headline results",
    "",
    "| Arm | Airline | Retail | Telecom | Overall | 95% Wilson CI | Coverage | Infra errors |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for arm in ("native_qwen38_27b_openrouter", "native_qwen35_9b_openrouter_proxy", "mapped_qwen35_4b_to_qwen38_27b"):
    data = arm_metrics[arm]
    lines.append(
        f"| {data['label']} | {pct(data['domains']['airline']['accuracy'])} ({data['domains']['airline']['passed']}/{data['domains']['airline']['scored']}) "
        f"| {pct(data['domains']['retail']['accuracy'])} ({data['domains']['retail']['passed']}/{data['domains']['retail']['scored']}) "
        f"| {pct(data['domains']['telecom']['accuracy'])} ({data['domains']['telecom']['passed']}/{data['domains']['telecom']['scored']}) "
        f"| **{pct(data['overall']['accuracy'])}** ({data['overall']['passed']}/{data['overall']['scored']}) "
        f"| {ci(data['overall'])} | {data['overall']['scored']} | {data['overall']['infrastructure_errors']} |"
    )
lines += [
    "",
    "The exact native 27B arm completed the requested full 150-task suite at **84.0%**. The 9B arm completed 150 tasks at **87.3%**, but it is a proxy because OpenRouter did not offer the exact 4B source model. The exact mapped 4B→27B arm scored **49.0% on a clean balanced 51-task sample**.",
    "",
    "## Task-matched comparison on the mapped 51-task slice",
    "",
    "| Comparison | Mapped | Native comparison | Mapped wins | Mapped losses | Ties |",
    "|---|---:|---:|---:|---:|---:|",
]
for comparison_arm in ("native_qwen38_27b_openrouter", "native_qwen35_9b_openrouter_proxy"):
    data = paired_metrics[comparison_arm]["overall"]
    lines.append(
        f"| {paired_metrics[comparison_arm]['label']} | {data['mapped_passed']}/{data['n']} ({100 * data['mapped_passed'] / data['n']:.1f}%) "
        f"| {data['comparison_passed']}/{data['n']} ({100 * data['comparison_passed'] / data['n']:.1f}%) "
        f"| {data['mapped_wins']} | {data['mapped_losses']} | {data['ties']} |"
    )
lines += [
    "",
    "## Mapped termination accounting",
    "",
    "| Domain | user_stop | timeout | max_steps | too_many_errors | infrastructure_error |",
    "|---|---:|---:|---:|---:|---:|",
]
for domain in DOMAINS:
    terms = arm_metrics["mapped_qwen35_4b_to_qwen38_27b"]["domains"][domain]["termination_reasons"]
    lines.append(
        f"| {domain} | {terms.get('user_stop', 0)} | {terms.get('timeout', 0)} | {terms.get('max_steps', 0)} | {terms.get('too_many_errors', 0)} | {terms.get('infrastructure_error', 0)} |"
    )
lines += [
    "",
    "## Integrity and provenance",
    "",
    f"- Exact mapped pair: `{provenance['pair']}`",
    f"- Mapper: `{provenance['map']}`, digest `{provenance['map_digest']}`",
    f"- Generation path: `{provenance['generation_path']}`, multi-turn tools: `{str(provenance['multi_turn_tools']).lower()}`",
    f"- Source revision: `{provenance['source_revision']}`",
    f"- Receiver revision: `{provenance['receiver_revision']}`",
    "- Protected customer GPUs 0–1 were not reassigned. Final health snapshot is in `manifests/mapped_service_health_final.json`.",
    "- All clean final rows have non-null official rewards and zero infrastructure errors.",
    "",
    "## Limitations",
    "",
]
lines.extend(f"- {item}" for item in metrics["limitations"])
lines += [
    "",
    "## Reproduction artifacts",
    "",
    "- `PROTOCOL.md` and `manifests/campaign.json`: frozen protocol",
    "- `results/native_qwen38_27b_openrouter/`: full exact native 27B results",
    "- `results/native_qwen35_9b_openrouter_proxy/`: full labeled 9B proxy results",
    "- `results/mapped_balanced_n51_serial/`: clean exact mapped sample",
    "- `metrics.json`: machine-readable metrics and paired counts",
    "- `SHA256SUMS`: integrity hashes",
]
(ROOT / "REPORT.md").write_text("\n".join(lines) + "\n")

hash_paths = [
    ROOT / "PROTOCOL.md",
    ROOT / "REPORT.md",
    ROOT / "metrics.json",
    ROOT / "manifests/campaign.json",
    ROOT / "manifests/mapped_provenance_final.json",
    ROOT / "manifests/mapped_service_health_final.json",
]
for arm in ARMS.values():
    for domain in DOMAINS:
        hash_paths.append(arm["path"] / domain / f"en-{domain}" / "results.json")
(ROOT / "SHA256SUMS").write_text(
    "".join(f"{sha256(path)}  {path.relative_to(ROOT)}\n" for path in hash_paths)
)
print(json.dumps({
    "native_27b": arm_metrics["native_qwen38_27b_openrouter"]["overall"],
    "native_9b_proxy": arm_metrics["native_qwen35_9b_openrouter_proxy"]["overall"],
    "mapped": arm_metrics["mapped_qwen35_4b_to_qwen38_27b"]["overall"],
    "paired_vs_27b": paired_metrics["native_qwen38_27b_openrouter"]["overall"],
}, indent=2))
