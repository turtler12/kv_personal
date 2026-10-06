"""Render development-only v5 figures from the strict rejected-run audit."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
AUDIT = HERE / 'remote-evidence' / 'independent-development-validation-v5.json'
LENGTHS = (1024, 2048, 4096, 8192)
ARMS = ('native', 'dense', 'sparse')
COLORS = {'native': '#1f4e79', 'dense': '#d97706', 'sparse': '#16803c'}
LABELS = {'native': 'Native Qwen', 'dense': 'Dense transfer', 'sparse': 'Sparse transfer'}
SELECTED_SHA = '1c5251b00aaaea14b31e348fa5929395d1d5d894a49e1d229716918cd932ecc6'


def load():
    audit = json.loads(AUDIT.read_text())
    if not (audit.get('protocol_valid') is True
            and audit.get('driver_accepted') is False
            and audit.get('scientific_acceptance_passed') is False):
        raise ValueError('expected a protocol-valid, scientifically rejected development audit')
    if audit.get('checkpoint_sha256') != SELECTED_SHA:
        raise ValueError('unexpected selected checkpoint')
    return audit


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


def quality(audit):
    figure, axis = plt.subplots(figsize=(8.4, 5.8))
    figure.subplots_adjust(left=.11, right=.98, top=.78, bottom=.24)
    metrics = audit['metrics']['per_bucket']
    for arm in ARMS:
        values = [100 * metrics[str(length)]['arms'][arm]['accuracy'] for length in LENGTHS]
        axis.plot(LENGTHS, values, marker='o', markersize=6, linewidth=2.2,
                  linestyle='--' if arm == 'dense' else '-', color=COLORS[arm], label=LABELS[arm])
    for length in LENGTHS:
        dense = metrics[str(length)]['arms']['dense']['correct']
        sparse = metrics[str(length)]['arms']['sparse']['correct']
        native = metrics[str(length)]['arms']['native']['correct']
        axis.annotate(f'{native}/64', (length, 100 * metrics[str(length)]['arms']['native']['accuracy']),
                      xytext=(0, 7), textcoords='offset points', ha='center', fontsize=8,
                      color=COLORS['native'])
        axis.annotate(f'{dense}/64', (length, 100 * metrics[str(length)]['arms']['dense']['accuracy']),
                      xytext=(15, -12 if dense > 5 else 24), textcoords='offset points',
                      ha='left', fontsize=8, color=COLORS['dense'])
        axis.annotate(f'{sparse}/64', (length, 100 * metrics[str(length)]['arms']['sparse']['accuracy']),
                      xytext=(15, 7), textcoords='offset points', ha='left', fontsize=8,
                      color=COLORS['sparse'])
    axis.axhline(95, color='#9a3412', linewidth=1.3, linestyle='--', label='95% quality threshold')
    axis.set_ylim(-2, 102)
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.0f}%'))
    axis.set_ylabel('Exact-answer accuracy')
    figure.suptitle('Llama 3.1 8B → Qwen2.5 72B', x=.11, y=.965,
                    ha='left', fontweight='bold', fontsize=15)
    figure.text(.11, .91,
                'DEVELOPMENT quality · selected step 384 · synthetic 8-record recall · SCIENTIFICALLY REJECTED\n'
                '8 shared fact sets × 8 questions per length · sharp transfer collapse at 2K–8K',
                fontsize=9, va='top')
    style(axis)
    axis.legend(frameon=False, loc='lower left', fontsize=8)
    figure.text(.11, .055,
                'No error bars: 64 questions per length share 8 fact sets; independent-question Wilson intervals would mislead.\n'
                'Dense and sparse have equal exact counts but fail generated-token/EOS parity (3, 24, 0, 57 mismatches at 1K–8K).\n'
                'Training ≤1K; 2K–8K are extrapolation. Counts are out of 64.',
                fontsize=8, color='#4b5563')
    save(figure, 'development-v5-quality')


def latency(audit):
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
    figure.suptitle('Llama 3.1 8B → Qwen2.5 72B', x=.11, y=.965,
                    ha='left', fontweight='bold', fontsize=15)
    figure.text(.11, .91,
                'DEVELOPMENT latency · selected step 384 · synthetic 8-record recall · REJECTED QUALITY\n'
                '192 paired timings per length (64 questions × 3 repeats)', fontsize=9, va='top')
    style(axis)
    axis.legend(frameon=False, ncol=3, loc='upper left')
    figure.text(.11, .055,
                'Fresh source prefill and cold metadata are included. Native, dense, and sparse use the same 3-H100 receiver placement.\n'
                'Transfer adds one H100 for Llama/mapper work; these are per-request latency, not equal-total-GPU throughput, comparisons.\n'
                'Quality and dense/sparse token-EOS parity were rejected; these are not final-results claims.',
                fontsize=8, color='#4b5563')
    save(figure, 'development-v5-latency')


def main():
    audit = load()
    quality(audit)
    latency(audit)


if __name__ == '__main__':
    main()
