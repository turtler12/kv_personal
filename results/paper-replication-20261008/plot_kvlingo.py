"""Render the completed three-seed ARC comparison as a research figure."""

import argparse
import json
import math
from pathlib import Path
import statistics

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output-prefix', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    if (report.get('schema') != 'kvlingo-arc-challenge-three-seed-aggregate.v1'
            or report.get('case_count') != 1172
            or report.get('training_seeds') != [42, 43, 44]):
        raise ValueError('Requires the completed full ARC aggregate for seeds 42/43/44')
    if len(report['runs']) != 3 or len({r['checkpoint']['sha256'] for r in report['runs']}) != 3:
        raise ValueError('Requires three distinct checkpoint artifacts')
    protocol = report['protocol']
    if (protocol.get('max_new_tokens') != 1024 or protocol.get('limit') is not None
            or protocol.get('decoding') != 'greedy'):
        raise ValueError('Unexpected ARC decoding protocol')
    summaries = report['scores']
    for arm in ('native', 'mapped'):
        summary = summaries[arm]
        seeds = summary['per_seed_accuracy']
        if set(seeds) != {'42', '43', '44'}:
            raise ValueError('Missing per-seed accuracy')
        mean = summary['item_mean_accuracy']
        values = [mean, summary['item_standard_error'], *seeds.values()]
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
            raise ValueError('Invalid accuracy or standard error')
        if not math.isclose(mean, statistics.mean(seeds.values()), abs_tol=1e-12):
            raise ValueError('Per-seed and item-averaged accuracy differ')

    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 11,
        'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none',
    })
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    fig.subplots_adjust(left=0.11, right=0.975, bottom=0.27, top=0.75)
    measured_color, paper_color = '#2D6591', '#B5BBC2'
    width = 0.32
    paper = report['paper_reference']
    for index, arm in enumerate(('native', 'mapped')):
        key = 'native_target' if arm == 'native' else 'mapped'
        mean, se = summaries[arm]['item_mean_accuracy'], summaries[arm]['item_standard_error']
        values = ((index - width / 2, mean, se, measured_color),
                  (index + width / 2, paper[f'{key}_mean'],
                   paper[f'{key}_item_standard_error'], paper_color))
        for x, value, error, color in values:
            ax.bar(x, 100 * value, width, color=color, zorder=3)
            ax.errorbar(x, 100 * value, yerr=100 * error, fmt='none',
                        color='#30363D', capsize=4, linewidth=1.1, zorder=4)
            ax.text(x, 100 * (value + error) + 2, f'{100 * value:.2f}',
                    ha='center', fontsize=10)
    ax.set_xticks((0, 1), ('Native Qwen3-1.7B prefill', 'Transferred Qwen3-0.6B cache'))
    ax.tick_params(axis='x', labelsize=10)
    ax.set_ylabel('ARC-Challenge accuracy (%)')
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis='y', color='#E2E5E8', linewidth=0.6, zorder=0)
    fig.suptitle('KV-Lingo: Qwen3-0.6B → Qwen3-1.7B', y=0.985, fontsize=15)
    fig.legend(handles=[Patch(color=measured_color, label='Measured: seeds 42, 43, 44'),
                        Patch(color=paper_color, label='Paper Table 9 (v1)')],
               loc='upper center', bbox_to_anchor=(0.5, 0.92), ncol=2, frameon=False)
    fig.text(0.11, 0.05,
             '1,172 test questions; error bars show ±1 item-level standard error after seed averaging.\n'
             'Measured results use a frozen zero-shot prompt and explicit-label parser.\n'
             'The author prompt/parser are unpublished; this is a paper-aligned proxy.\n'
             'Sources: three-seed aggregate JSON; arXiv:2609.32610v1, Table 9.',
             fontsize=9, linespacing=1.45)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'svg'):
        fig.savefig(args.output_prefix.with_suffix(f'.{extension}'), dpi=200, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
