"""Render development-only figures from the independently validated v4 audit."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
AUDIT = HERE / 'remote-evidence' / 'independent-development-validation-v4.json'
LENGTHS = (1024, 2048, 4096, 8192)
ARMS = ('native', 'dense', 'sparse')
COLORS = {'native': '#1f4e79', 'dense': '#d97706', 'sparse': '#16803c'}
LABELS = {'native': 'Native Qwen', 'dense': 'Dense transfer', 'sparse': 'Sparse transfer'}


def load():
    audit = json.loads(AUDIT.read_text())
    if not (audit.get('protocol_valid') is True and audit.get('driver_accepted') is False
            and audit.get('scientific_acceptance_passed') is False):
        raise ValueError('expected a protocol-valid, scientifically rejected development audit')
    if audit.get('checkpoint_sha256') != 'f0ef2e3d25d13a61e2fe7dc1fe186d90552eb3423e5c5346ad208073c67d6e8e':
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
    figure, axis = plt.subplots(figsize=(8.2, 5.6))
    figure.subplots_adjust(left=.11, right=.98, top=.78, bottom=.21)
    metrics = audit['metrics']['per_bucket']
    if any(metrics[str(length)]['arms']['dense']['correct'] !=
           metrics[str(length)]['arms']['sparse']['correct'] for length in LENGTHS):
        raise ValueError('combined quality curve requires equal dense/sparse accuracy')
    for arm in ('native', 'sparse'):
        values = [100 * metrics[str(length)]['arms'][arm]['accuracy'] for length in LENGTHS]
        axis.plot(LENGTHS, values, marker='o', markersize=6, linewidth=2.2,
                  color=COLORS[arm],
                  label=LABELS[arm] if arm == 'native' else 'Dense / sparse transfer (identical)')
        for length, value in zip(LENGTHS, values, strict=True):
            count = metrics[str(length)]['arms'][arm]['correct']
            axis.annotate(f'{count}/64', (length, value), xytext=(0, 7),
                          textcoords='offset points', ha='center', fontsize=8,
                          color=COLORS[arm])
    axis.axhline(95, color='#9a3412', linewidth=1.3, linestyle='--', label='95% quality threshold')
    axis.set_ylim(85, 101)
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.0f}%'))
    axis.set_ylabel('Exact-answer accuracy')
    figure.suptitle('Llama 3.1 8B → Qwen2.5 72B', x=.11, y=.965,
                    ha='left', fontweight='bold', fontsize=15)
    figure.text(.11, .91,
                'DEVELOPMENT quality · selected step 512 · synthetic recall\n'
                '8 fact sets × 8 questions per length · REJECTED: 8K unchanged wrong-source 43/48 (89.6%)',
                fontsize=9, va='top')
    style(axis)
    axis.legend(frameon=False, loc='lower left', fontsize=8)
    figure.text(.11, .055,
                'No error bars: the 64 questions per length share 8 fact sets; independent-question Wilson intervals would mislead.\n'
                'Dense/sparse generated-token and EOS parity passed. Training ≤1K; 2K–8K are extrapolation; counts are out of 64.',
                fontsize=8, color='#4b5563')
    save(figure, 'development-v4-quality')


def latency(audit):
    figure, axis = plt.subplots(figsize=(8.2, 5.6))
    figure.subplots_adjust(left=.11, right=.98, top=.78, bottom=.21)
    metrics = audit['metrics']['per_bucket']
    for arm in ARMS:
        values = [metrics[str(length)]['arms'][arm]['median_total_first_logit_ms'] for length in LENGTHS]
        axis.plot(LENGTHS, values, marker='o', markersize=6, linewidth=2.2,
                  color=COLORS[arm], label=LABELS[arm])
    for length in LENGTHS:
        paired = metrics[str(length)]['paired']['sparse_vs_native']
        axis.annotate(f"{paired['median_percent_saved']:.1f}% saved",
                      (length, metrics[str(length)]['arms']['sparse']['median_total_first_logit_ms']),
                      xytext=(18, 8) if length == 1024 else ((0, -9) if length >= 4096 else (0, 8)),
                      textcoords='offset points', ha='left' if length == 1024 else 'center', fontsize=8,
                      va='top' if length >= 4096 else 'baseline',
                      color=COLORS['sparse'])
    axis.set_ylim(bottom=0)
    axis.set_ylabel('Median total first-logit latency (ms)')
    figure.suptitle('Llama 3.1 8B → Qwen2.5 72B', x=.11, y=.965,
                    ha='left', fontweight='bold', fontsize=15)
    figure.text(.11, .91,
                'DEVELOPMENT latency · selected step 512 · synthetic recall\n'
                '192 paired timings per length (64 questions × 3 repeats)',
                fontsize=9, va='top')
    style(axis)
    axis.legend(frameon=False, ncol=3, loc='upper left')
    figure.text(.11, .055,
                'Fresh source prefill and cold metadata are included. Native, dense, and sparse use the same 3-GPU receiver placement.\n'
                'Transfer also uses one H100 for Llama/mapper work; these are per-request latency, not equal-total-GPU throughput, comparisons.\n'
                'Quality was rejected; these development timing observations are not final-results claims.',
                fontsize=8, color='#4b5563')
    save(figure, 'development-v4-latency')


def main():
    audit = load()
    quality(audit)
    latency(audit)


if __name__ == '__main__':
    main()
