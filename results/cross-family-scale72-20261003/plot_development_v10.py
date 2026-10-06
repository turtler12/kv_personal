"""Render V10 development figures only from a completed strict audit."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
AUDIT = HERE / 'remote-evidence' / 'independent-development-validation-v10.json'
TOKENIZER_AUDIT = HERE / 'remote-evidence' / 'campaign-v10-development-tokenizer-audit.json'
SELECTION = HERE / 'remote-evidence' / 'campaign-v10' / 'development' / 'selection.json'
ROWS = HERE / 'remote-evidence' / 'campaign-v10' / 'development' / 'paired-rows.jsonl'
LENGTHS = (1024, 2048, 4096, 8192)
ARMS = ('native', 'dense', 'sparse')
COLORS = {'native': '#1f4e79', 'dense': '#d97706', 'sparse': '#16803c'}
LABELS = {'native': 'Native Qwen', 'dense': 'Dense transfer', 'sparse': 'Sparse transfer'}
OUTPUTS = (
    'development-v10-quality.png', 'development-v10-quality.pdf',
    'development-v10-latency.png', 'development-v10-latency.pdf',
    'DEVELOPMENT-v10-RESULTS.md',
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def load() -> tuple[dict, dict, dict, list[dict]]:
    audit = json.loads(AUDIT.read_text())
    if not (audit.get('schema_version') == 'independent-scale72-development-validation/v1'
            and audit.get('campaign') == 'campaign-v10'
            and audit.get('protocol_valid') is True and audit.get('raw_rows') == 3840
            and isinstance(audit.get('driver_accepted'), bool)
            and audit.get('driver_accepted') is audit.get('scientific_acceptance_passed')):
        raise ValueError('expected a completed, protocol-valid v10 development audit')
    accepted = audit['scientific_acceptance_passed']
    expected_verdict = 'ACCEPTED.json' if accepted else 'REJECTED.json'
    verdict_path = SELECTION.parent / expected_verdict
    if (audit.get('verdict') != expected_verdict
            or audit['artifact_sha256']['verdict'] != sha(verdict_path)):
        raise ValueError('development verdict differs from strict acceptance result')
    gates = audit.get('acceptance_gates', {})
    if gates.get('all_timing_logits_finite') is not True:
        raise ValueError('v10 evidence must show finite timing logits')
    tokenizer = json.loads(TOKENIZER_AUDIT.read_text())
    if (tokenizer.get('validation_passed') is not True
            or tokenizer.get('cpu_only') is not True
            or tokenizer.get('campaign') != 'campaign-v10'
            or tokenizer.get('case_count') != 256
            or audit['artifact_sha256']['tokenizer_audit'] != sha(TOKENIZER_AUDIT)):
        raise ValueError('tokenizer-audit binding differs')
    selection = json.loads(SELECTION.read_text())
    if (selection.get('step') not in (0, 128, 256, 384, 512)
            or selection.get('checkpoint_sha256') != audit.get('checkpoint_sha256')
            or audit['artifact_sha256']['selection'] != sha(SELECTION)
            or selection.get('checkpoint') != str(
                Path('/home/ubuntu/cross-family-scale72-20261003/campaign-v10/train/checkpoints')
                / f"step-{selection['step']:05d}.pt")):
        raise ValueError('development audit does not bind a permitted selected checkpoint')
    matching = [candidate for candidate in selection.get('candidates', [])
                if candidate.get('step') == selection['step']]
    candidates = selection.get('candidates', [])
    if (selection.get('rule')
            != 'highest development exact-answer accuracy, then lower first-token NLL, then earliest step'
            or [candidate.get('step') for candidate in candidates] != [0, 128, 256, 384, 512]
            or any(candidate.get('validation_errors') != [] for candidate in candidates)
            or len(matching) != 1):
        raise ValueError('selected checkpoint does not match its frozen candidate record')
    best = max(candidates, key=lambda candidate: (
        candidate['accuracy'], -candidate['mean_gold_first_token_nll'], -candidate['step']))
    if (best != matching[0]
            or matching[0].get('checkpoint_sha256') != selection['checkpoint_sha256']
            or matching[0].get('accuracy') != selection.get('accuracy')
            or matching[0].get('mean_gold_first_token_nll')
            != selection.get('mean_gold_first_token_nll')):
        raise ValueError('selected checkpoint does not match its frozen candidate record')
    expected_selection = {
        f'selection-step-{step:05d}{suffix}'
        for step in (0, 128, 256, 384, 512)
        for suffix in ('.jsonl', '.summary.json')
    }
    if set(audit['selection_artifact_sha256']) != expected_selection:
        raise ValueError('selection artifact set differs')
    for name, expected in audit['selection_artifact_sha256'].items():
        if sha(SELECTION.parent / name) != expected:
            raise ValueError('selection-artifact binding differs: ' + name)
    rows = jsonl(ROWS)
    if sha(ROWS) != audit['artifact_sha256']['paired_rows'] or len(rows) != 3840:
        raise ValueError('paired-row binding differs')
    return audit, tokenizer, selection, rows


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


def parity_mismatches(rows: list[dict]) -> tuple[int, dict[int, int]]:
    indexed = {(row['case'], row['repeat'], row['arm']): row for row in rows}
    mismatches = []
    for key, dense in indexed.items():
        if key[2] != 'dense':
            continue
        sparse = indexed[(key[0], key[1], 'sparse')]
        if (dense['generated_ids'], dense['terminated']) != (sparse['generated_ids'], sparse['terminated']):
            mismatches.append(dense)
    return len(mismatches), dict(Counter(row['bucket'] for row in mismatches))


def quality(audit: dict, selection: dict, rows: list[dict]):
    figure, axis = plt.subplots(figsize=(8.4, 5.8))
    figure.subplots_adjust(left=.11, right=.98, top=.78, bottom=.25)
    metrics = audit['metrics']['per_bucket']
    for arm in ARMS:
        values = [100 * metrics[str(length)]['arms'][arm]['accuracy'] for length in LENGTHS]
        axis.plot(LENGTHS, values, marker='o', markersize=6, linewidth=2.2,
                  linestyle='--' if arm == 'dense' else '-', color=COLORS[arm], label=LABELS[arm])
    for length in LENGTHS:
        for arm, offset in (('native', (0, 7)), ('dense', (15, -12)), ('sparse', (15, 7))):
            metric = metrics[str(length)]['arms'][arm]
            if arm == 'native':
                horizontal = 'center'
            elif length == 8192:
                offset = (-12, offset[1])
                horizontal = 'right'
            else:
                horizontal = 'left'
            axis.annotate(f"{metric['correct']}/64", (length, 100 * metric['accuracy']), xytext=offset,
                          textcoords='offset points', ha=horizontal,
                          fontsize=8, color=COLORS[arm])
    axis.axhline(95, color='#9a3412', linewidth=1.3, linestyle='--', label='95% quality threshold')
    axis.set_ylim(-2, 102)
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.0f}%'))
    axis.set_ylabel('Exact-answer accuracy')
    mismatch_count, by_length = parity_mismatches(rows)
    accepted = audit['scientific_acceptance_passed']
    status = 'ACCEPTED FOR FRESH FINAL' if accepted else 'SCIENTIFICALLY REJECTED'
    mismatch_text = (f'{mismatch_count} repeated rows across ' +
                     ', '.join(f'{length // 1024}K={count}' for length, count in sorted(by_length.items()))
                     if mismatch_count else 'none')
    figure.suptitle('Llama 3.1 8B → Qwen2.5 72B', x=.11, y=.965, ha='left', fontweight='bold', fontsize=15)
    figure.text(.11, .91,
                f"DEVELOPMENT quality · selected step {selection['step']} · synthetic 8-record recall · {status}\n"
                f"8 shared fact sets × 8 questions per length · dense/sparse mismatch: {mismatch_text}",
                fontsize=9, va='top')
    style(axis)
    axis.legend(frameon=False, loc='lower left', fontsize=8)
    figure.text(.11, .055,
                'No error bars: 64 questions per length share 8 fact sets; independent-question Wilson intervals would mislead.\n'
                f"All timing logits are finite; exact dense/sparse token/EOS parity {'passes' if mismatch_count == 0 else 'fails'}.\n"
                'Training ≤1K; 2K–8K are extrapolation. Counts are out of 64. Development is separate from fresh-final evaluation.',
                fontsize=8, color='#4b5563')
    save(figure, 'development-v10-quality')


def latency(audit: dict, selection: dict):
    figure, axis = plt.subplots(figsize=(8.4, 5.8))
    figure.subplots_adjust(left=.11, right=.98, top=.78, bottom=.25)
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
                f"DEVELOPMENT latency · selected step {selection['step']} · synthetic 8-record recall · "
                f"{'ACCEPTED FOR FRESH FINAL' if audit['scientific_acceptance_passed'] else 'REJECTED QUALITY'}\n"
                '192 paired timings per length (64 questions × 3 repeats)', fontsize=9, va='top')
    style(axis)
    axis.legend(frameon=False, ncol=3, loc='upper left')
    figure.text(.11, .055,
                'Fresh source prefill and cold metadata are included. Native, dense, and sparse use the same 3-H100 receiver placement.\n'
                'Transfer adds one H100 for Llama/mapper work; these are per-request first-logit latency, not equal-total-GPU throughput.\n'
                'This ends at first-logit timing, not generated-answer end. Development results are not fresh-final results.',
                fontsize=8, color='#4b5563')
    save(figure, 'development-v10-latency')


def report(audit: dict, tokenizer: dict, selection: dict, rows: list[dict]):
    metrics, gates = audit['metrics']['per_bucket'], audit['acceptance_gates']
    failed = sorted(name for name, passed in gates.items() if not passed)
    failed_text = ', '.join(failed) if failed else 'none'
    quality_table = []
    latency_table = []
    for length in LENGTHS:
        arms = metrics[str(length)]['arms']
        saved = metrics[str(length)]['paired']['sparse_vs_native']['median_percent_saved']
        quality_table.append(
            f"| {length // 1024}K | {arms['native']['correct']}/64 ({100 * arms['native']['accuracy']:.2f}%) | "
            f"{arms['dense']['correct']}/64 ({100 * arms['dense']['accuracy']:.2f}%) | "
            f"{arms['sparse']['correct']}/64 ({100 * arms['sparse']['accuracy']:.2f}%) |"
        )
        latency_table.append(
            f"| {length // 1024}K | {arms['native']['median_total_first_logit_ms']:.2f} | "
            f"{arms['dense']['median_total_first_logit_ms']:.2f} | "
            f"{arms['sparse']['median_total_first_logit_ms']:.2f} | {saved:.2f}% |"
        )
    ranges = defaultdict(list)
    for case_id, value in tokenizer['cases'].items():
        match = re.search(r'-t(\d+)-q\d+$', case_id)
        if match is None:
            raise ValueError('tokenizer-audit case ID lacks a context length')
        ranges[int(match.group(1))].append(value['target_prefix_tokens'])
    range_text = ', '.join(f"{length // 1024}K: {min(values)}–{max(values)}" for length, values in sorted(ranges.items()))
    mismatch_count, mismatch_buckets = parity_mismatches(rows)
    accepted = audit['scientific_acceptance_passed']
    status = 'accepted for a fresh-final evaluation' if accepted else 'scientifically rejected'
    verdict_sentence = ('passed scientific acceptance for a fresh-final evaluation'
                        if accepted else 'confirmed scientific rejection')
    parity = ('passes with exact generated-token/EOS equality' if mismatch_count == 0 else
              f"fails for {mismatch_count} repeated rows across " +
              ', '.join(f'{length // 1024}K={count}' for length, count in sorted(mismatch_buckets.items())))
    content = f"""# Development v10 results — {status}

These strict-audit, development-only results evaluate a residual-only Llama 3.1
8B → Qwen2.5 72B cache translator on synthetic 8-record box recall. This is not a final
benchmark or a fresh-final result. Quality and timing use selected checkpoint step {selection['step']}
(`{audit['checkpoint_sha256']}`).

The independent audit marked the 3,840 raw-row evidence chain protocol-valid and
{verdict_sentence}. All timing logits are finite. Exact
dense/sparse generated-token and EOS parity {parity}. Development evidence does
not make a fresh-final quality or deployment claim.

Each length contains 64 questions from 8 shared fact sets × 8 questions. No
independent-question confidence intervals are shown because those questions are
not independent. Training used contexts up to 1K; 2K–8K are extrapolation. The
CPU tokenizer audit measured target prefix-token ranges: {range_text}.

![Development v10 quality](development-v10-quality.png)

![Development v10 latency](development-v10-latency.png)

| Context | Native exact | Dense exact | Sparse exact |
| --- | ---: | ---: | ---: |
{chr(10).join(quality_table)}

| Context | Native median ms | Dense median ms | Sparse median ms | Sparse vs native savings |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(latency_table)}

Failed acceptance gates: `{failed_text}`.

Median total first-logit latency uses 192 paired timings per length (64
questions × 3 repeats), including fresh source prefill and cold metadata.
Native, dense, and sparse share the same three-H100 Qwen receiver placement.
Transfer adds one H100 for Llama/mapper work (four total versus three for native), so these are per-request
first-logit latency comparisons, not equal-total-GPU throughput comparisons;
they do not measure generated-answer end-to-end latency.

Source: [independent v10 development audit](remote-evidence/independent-development-validation-v10.json),
SHA-256 `{sha(AUDIT)}`; and [CPU tokenizer audit](remote-evidence/campaign-v10-development-tokenizer-audit.json),
SHA-256 `{sha(TOKENIZER_AUDIT)}`.
"""
    with (HERE / 'DEVELOPMENT-v10-RESULTS.md').open('x') as stream:
        stream.write(content)


def main():
    existing = [name for name in OUTPUTS if (HERE / name).exists()]
    if existing:
        raise FileExistsError('refusing to overwrite V10 development artifacts: ' + ', '.join(existing))
    audit, tokenizer, selection, rows = load()
    quality(audit, selection, rows)
    latency(audit, selection)
    report(audit, tokenizer, selection, rows)


if __name__ == '__main__':
    main()
