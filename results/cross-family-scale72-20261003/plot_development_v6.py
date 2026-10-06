"""Render development-only v6 figures only from the validated rejected-run audit."""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
AUDIT = HERE / 'remote-evidence' / 'independent-development-validation-v6.json'
TOKENIZER_AUDIT = HERE / 'remote-evidence' / 'campaign-v6-development-tokenizer-audit.json'
SELECTION = HERE / 'remote-evidence' / 'campaign-v6' / 'development' / 'selection.json'
LENGTHS = (1024, 2048, 4096, 8192)
ARMS = ('native', 'dense', 'sparse')
COLORS = {'native': '#1f4e79', 'dense': '#d97706', 'sparse': '#16803c'}
LABELS = {'native': 'Native Qwen', 'dense': 'Dense transfer', 'sparse': 'Sparse transfer'}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load() -> tuple[dict, dict, dict]:
    audit = json.loads(AUDIT.read_text())
    if not (audit.get('protocol_valid') is True
            and audit.get('driver_accepted') is False
            and audit.get('scientific_acceptance_passed') is False):
        raise ValueError('expected a protocol-valid, scientifically rejected development audit')
    gates = audit.get('acceptance_gates', {})
    if gates.get('all_timing_logits_finite') is not True or gates.get('dense_sparse_generated_token_eos_exact') is not True:
        raise ValueError('v6 figures require finite timing logits and dense/sparse parity')
    failed = sorted(name for name, passed in gates.items() if not passed)
    if not any(('sparse_accuracy' in name or 'sparse_native_gap' in name or 'wrong_source' in name)
               for name in failed):
        raise ValueError('expected a rejected primary/control quality gate')
    tokenizer = json.loads(TOKENIZER_AUDIT.read_text())
    if tokenizer.get('validation_passed') is not True:
        raise ValueError('tokenizer audit must pass')
    if audit.get('artifact_sha256', {}).get('tokenizer_audit') != sha(TOKENIZER_AUDIT):
        raise ValueError('development audit does not bind tokenizer audit')
    selection = json.loads(SELECTION.read_text())
    selection_artifacts = audit.get('selection_artifact_sha256')
    if not isinstance(selection_artifacts, dict):
        raise ValueError('development audit lacks selection raw-artifact bindings')
    for name, expected in selection_artifacts.items():
        if sha(SELECTION.parent / name) != expected:
            raise ValueError('development audit selection binding differs: ' + name)
    if selection.get('checkpoint_sha256') != audit.get('checkpoint_sha256'):
        raise ValueError('development audit does not bind the selected checkpoint')
    return audit, tokenizer, selection


def style(axis):
    axis.set_xscale('log', base=2)
    axis.set_xticks(LENGTHS, labels=['1K', '2K', '4K', '8K'])
    axis.set_xlabel('Context length (Qwen tokens; 1K = 1,024)')
    axis.grid(axis='y', alpha=.24, linewidth=.8)
    axis.spines[['top', 'right']].set_visible(False)


def save(figure, stem):
    for suffix in ('.png', '.pdf'):
        figure.savefig(HERE / f'{stem}{suffix}', dpi=300, bbox_inches='tight')
    plt.close(figure)


def quality(audit, selection):
    figure, axis = plt.subplots(figsize=(8.4, 5.8))
    figure.subplots_adjust(left=.11, right=.98, top=.78, bottom=.24)
    metrics = audit['metrics']['per_bucket']
    for arm in ARMS:
        values = [100 * metrics[str(length)]['arms'][arm]['accuracy'] for length in LENGTHS]
        axis.plot(LENGTHS, values, marker='o', markersize=6, linewidth=2.2,
                  linestyle='--' if arm == 'dense' else '-', color=COLORS[arm], label=LABELS[arm])
    for length in LENGTHS:
        for arm, offset in (('native', (0, 7)), ('dense', (15, -12)), ('sparse', (15, 7))):
            metric = metrics[str(length)]['arms'][arm]
            axis.annotate(f"{metric['correct']}/64", (length, 100 * metric['accuracy']), xytext=offset,
                          textcoords='offset points', ha='center' if arm == 'native' else 'left',
                          fontsize=8, color=COLORS[arm])
    axis.axhline(95, color='#9a3412', linewidth=1.3, linestyle='--', label='95% quality threshold')
    axis.set_ylim(-2, 102)
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.0f}%'))
    axis.set_ylabel('Exact-answer accuracy')
    figure.suptitle('Llama 3.1 8B → Qwen2.5 72B', x=.11, y=.965, ha='left', fontweight='bold', fontsize=15)
    figure.text(.11, .91,
                f"DEVELOPMENT quality · selected step {selection['step']} · synthetic 8-record recall · SCIENTIFICALLY REJECTED\n"
                '8 shared fact sets × 8 questions per length · primary/control quality gates fail',
                fontsize=9, va='top')
    style(axis)
    axis.legend(frameon=False, loc='lower left', fontsize=8)
    figure.text(.11, .055,
                'No error bars: 64 questions per length share 8 fact sets; independent-question Wilson intervals would mislead.\n'
                'Dense/sparse generated-token and EOS parity is exact, and all timing logits are finite; quality/control gates still fail.\n'
                'Training ≤1K; 2K–8K are extrapolation. Counts are out of 64.',
                fontsize=8, color='#4b5563')
    save(figure, 'development-v6-quality')


def latency(audit, selection):
    figure, axis = plt.subplots(figsize=(8.4, 5.8))
    figure.subplots_adjust(left=.11, right=.98, top=.78, bottom=.24)
    metrics = audit['metrics']['per_bucket']
    for arm in ARMS:
        values = [metrics[str(length)]['arms'][arm]['median_total_first_logit_ms'] for length in LENGTHS]
        axis.plot(LENGTHS, values, marker='o', markersize=6, linewidth=2.2,
                  linestyle='--' if arm == 'dense' else '-', color=COLORS[arm], label=LABELS[arm])
    for length in LENGTHS:
        paired = metrics[str(length)]['paired']['sparse_vs_native']
        sparse = metrics[str(length)]['arms']['sparse']['median_total_first_logit_ms']
        axis.annotate(f"{paired['median_percent_saved']:.1f}% saved", (length, sparse),
                      xytext=(18, 8) if length == 1024 else ((0, -9) if length >= 4096 else (0, 8)),
                      textcoords='offset points', ha='left' if length == 1024 else 'center', fontsize=8,
                      va='top' if length >= 4096 else 'baseline', color=COLORS['sparse'])
    axis.set_ylim(bottom=0)
    axis.set_ylabel('Median total first-logit latency (ms)')
    figure.suptitle('Llama 3.1 8B → Qwen2.5 72B', x=.11, y=.965, ha='left', fontweight='bold', fontsize=15)
    figure.text(.11, .91,
                f"DEVELOPMENT latency · selected step {selection['step']} · synthetic 8-record recall · REJECTED QUALITY\n"
                '192 paired timings per length (64 questions × 3 repeats)', fontsize=9, va='top')
    style(axis)
    axis.legend(frameon=False, ncol=3, loc='upper left')
    figure.text(.11, .055,
                'Fresh source prefill and cold metadata are included. Native, dense, and sparse use the same 3-H100 receiver placement.\n'
                'Transfer adds one H100 for Llama/mapper work; these are per-request first-logit latency, not equal-total-GPU throughput.\n'
                'This ends at first-logit timing, not generated-answer end; rejected quality prevents any final-results claim.',
                fontsize=8, color='#4b5563')
    save(figure, 'development-v6-latency')


def report(audit, tokenizer, selection):
    metrics = audit['metrics']['per_bucket']
    gates = audit['acceptance_gates']
    failed = sorted(name for name, passed in gates.items() if not passed)
    rows = []
    for length in LENGTHS:
        bucket = metrics[str(length)]
        arms = bucket['arms']
        rows.append(
            f"| {length // 1024}K | {arms['native']['correct']}/64 ({100 * arms['native']['accuracy']:.2f}%) | "
            f"{arms['dense']['correct']}/64 ({100 * arms['dense']['accuracy']:.2f}%) | "
            f"{arms['sparse']['correct']}/64 ({100 * arms['sparse']['accuracy']:.2f}%) | "
            f"{bucket['paired']['sparse_vs_native']['median_percent_saved']:.2f}% |"
        )
    ranges = defaultdict(list)
    for case_id, value in tokenizer['cases'].items():
        match = re.search(r'-t(\d+)-q\d+$', case_id)
        if match is None:
            raise ValueError('tokenizer-audit case ID lacks its evaluated context length')
        ranges[int(match.group(1))].append(value['target_prefix_tokens'])
    ranges_text = ', '.join(
        f"{length // 1024}K: {min(values)}–{max(values)}"
        for length, values in sorted(ranges.items())
    )
    content = f"""# Development v6 results — scientifically rejected

These strict-audit, development-only results evaluate a Llama 3.1 8B → Qwen2.5
72B cache translator on synthetic 8-record box recall. This is not a final
benchmark. Quality and timing use selected checkpoint step {selection['step']}
(`{audit['checkpoint_sha256']}`).

The independent protocol audit accepted the evidence chain over 3,840 paired
raw rows, but scientific acceptance rejected the run. Dense/sparse
generated-token and EOS parity is exact and all timing logits are finite; the
primary transfer-quality and counterfactual-control gates still fail. The
latency observations therefore make no final-quality or deployment claim.

Each length contains 64 questions from 8 shared fact sets × 8 questions. No
independent-question confidence intervals are shown because those questions are
not independent. Training used contexts up to 1K; 2K–8K are extrapolation.
The CPU tokenizer audit measured target prefix-token ranges: {ranges_text}.

![Development v6 quality](development-v6-quality.png)

![Development v6 latency](development-v6-latency.png)

| Context | Native exact | Dense exact | Sparse exact | Sparse vs native median savings |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

Failed acceptance gates: `{', '.join(failed)}`.

Median total first-logit latency uses 192 paired timings per length (64
questions × 3 repeats), including fresh source prefill and cold metadata.
Native, dense, and sparse share the same three-H100 Qwen receiver placement.
Transfer adds one H100 for Llama/mapper work, so these are per-request
first-logit latency comparisons, not equal-total-GPU throughput comparisons;
they do not measure generated-answer end-to-end latency.

Source: [independent v6 development audit](remote-evidence/independent-development-validation-v6.json),
SHA-256 `{sha(AUDIT)}`; and [CPU tokenizer audit](remote-evidence/campaign-v6-development-tokenizer-audit.json),
SHA-256 `{sha(TOKENIZER_AUDIT)}`.
"""
    (HERE / 'DEVELOPMENT-v6-RESULTS.md').write_text(content)


def main():
    audit, tokenizer, selection = load()
    quality(audit, selection)
    latency(audit, selection)
    report(audit, tokenizer, selection)


if __name__ == '__main__':
    main()
