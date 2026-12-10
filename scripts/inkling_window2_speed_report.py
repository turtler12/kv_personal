"""Render archived window2 measured TTFT and additive phase evidence; no extrapolation."""

import argparse
import base64
import hashlib
import html
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

PHASES = {
    'receiver_clock': 'Request setup',
    'arena_allocation': 'Buffer allocation',
    'parallel_auxiliary_and_mini': 'Concurrent Small auxiliary + Mini',
    'native_opening': 'Native opening',
    'map_and_handoff': 'Map + handoff',
    'receiver_to_first_token': 'Receiver to first token',
    'unattributed': 'Other client overhead',
}
COLORS = ['#b9b4aa', '#dfd8ca', '#a0cadc', '#7898ac', '#5e896d', '#174e72', '#dddede']


def read(path):
    return json.loads(path.read_text())


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate(rows):
    """Select the real median-total observation, never sum unrelated phase medians."""
    if not rows or any(r['status'] != 'ok' for r in rows):
        raise ValueError('aggregation requires successful measured rows')
    ordered = sorted(rows, key=lambda r: r['seconds'])
    representative = ordered[(len(ordered)-1)//2]
    return dict(n=len(rows), median_seconds=median(r['seconds'] for r in rows),
                min_seconds=ordered[0]['seconds'], max_seconds=ordered[-1]['seconds'],
                representative_seconds=representative['seconds'],
                representative_uid=representative['uid'],
                representative_phases_seconds=representative['phases_seconds'],
                phase_selection='lower middle actual total-time trial; identical to median for odd n',
                prompt_hashes=sorted(r['prompt_sha256'] for r in rows), rows=rows)


def load(root):
    sources, groups, quality, audits, errors = [], defaultdict(list), [], [], []
    for path in sorted((root/'results').glob('*/summary.json')):
        summary = read(path)
        run = path.parent.name
        sources.append(dict(path=str(path), sha256=file_sha(path), complete=summary.get('complete', True)))
        if summary.get('quality_mode'):
            quality.append(dict(run=run, summary=summary))
            continue
        if summary.get('scope', '').startswith('native synchronous'):
            records = [read(p) for p in path.parent.glob('*.json')]
            records = [r for r in records if 'call_seconds' in r]
            for r in records:
                key = (run, 'native-floor', r['prompt_tokens'], 'warmed runtime')
                groups[key].append(dict(uid=r['uid'], status=r['status'], seconds=r['call_seconds'],
                    prompt_sha256=r['input_ids_sha256'], phases_seconds={}, raw=r,
                    measurement_scope=summary['scope']))
            continue
        execution = summary.get('execution_recipe', {})
        for r in summary.get('records', []):
            if r['status'] != 'ok':
                errors.append(dict(run=run, row=r))
                continue
            if 'client_ttft_ms' not in r:
                continue
            phase = {k: v/1000 for k, v in r['phases_ms'].items()}
            total = r['client_ttft_ms']/1000
            residual = total-sum(phase.values())
            if residual < -0.002:
                raise ValueError(f'{run}: phases exceed measured total')
            phase['unattributed'] = max(0, residual)
            opening = r.get('opening_reuse', {})
            mode = ('first use' if run.endswith('-n1') else 'cold prompt')
            if execution.get('opening_reuse'):
                mode = 'opening cache ' + ('warm' if opening.get('warm_hit') else 'cold fill')
            key = (run, r['arm'], r['prompt_tokens'], mode)
            groups[key].append(dict(uid=r['uid'], status=r['status'], seconds=total,
                prompt_sha256=r['original_input_ids_sha256'], phases_seconds=phase, raw=r,
                recipe=summary.get('composite_recipe'), execution=execution,
                measurement_scope='client wall from token IDs through first returned target token'))
    for path in sorted((root/'results').glob('*/proof.json')):
        audits.append(dict(run=path.parent.name, path=str(path), sha256=file_sha(path), proof=read(path)))
    cells = [dict(run=k[0], arm=k[1], prompt_tokens=k[2], mode=k[3], **aggregate(v))
             for k, v in groups.items()]
    # Only compare exact prompt multisets. Chunk/memory/runtime remain explicit in raw rows.
    for c in cells:
        if c['arm'] != 'mapped':
            continue
        paired = [n for n in cells if n['arm']=='native-small' and n['run']==c['run']
                  and n['prompt_hashes']==c['prompt_hashes']]
        fast = [n for n in cells if n['arm']=='native-floor'
                and n['prompt_hashes']==c['prompt_hashes']]
        c['paired_native_speedup'] = paired[0]['median_seconds']/c['median_seconds'] if paired else None
        c['fastest_native_speedup'] = min(n['median_seconds'] for n in fast)/c['median_seconds'] if fast else None
    return dict(scope='measured window2 only; no extrapolation', cells=cells,
                quality=quality, audits=audits, errors=errors, sources=sources)


def evidence_label(data, cell):
    if cell['arm'] != 'mapped':
        return 'native control'
    run = cell['run']
    gate = ('nominee-drift-c8192' if 'c8192' in run else
            'shallow-overlay-gate' if run.startswith('shallow') else 'nominee-gate')
    audit = next((a['proof'] for a in data['audits'] if a['run'] == gate), None)
    if audit is None:
        return 'parity receipt unavailable'
    exact = audit.get('complete') and all(
        r.get('all_target_tensors_equal') == 2304 for r in audit.get('items', []))
    if not audit.get('items'):
        exact = False
    if 'c8192' in run:
        return 'changed scheduling; ' + ('state parity passed' if exact else 'numerical drift; QA not inherited')
    if run.startswith('shallow'):
        return 'diagnostic bounded candidate; ' + ('overlay parity passed' if exact else 'parity incomplete')
    return 'frozen quality-route state parity passed' if exact else 'state parity incomplete'


def label(cell):
    run, arm = cell['run'], cell['arm']
    if arm == 'native-floor':
        return 'Native Small direct · best tested scheduling'
    if arm == 'native-small':
        return 'Native Small HTTP · ' + run
    return run + (' · ' + cell['mode'] if 'reuse' in run else '')


def render(data, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cells = data['cells']
    if not cells:
        raise ValueError('no completed measured observations; refusing an empty chart')
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 1, figsize=(13, 10), gridspec_kw={'height_ratios': [1, 1.1]})
    series = defaultdict(list)
    for c in cells:
        # Explicitly keep one-time setup separate from repeatable runtime measurements.
        if c['mode'] == 'first use':
            continue
        if c['arm'] == 'native-small' and (not c['run'].startswith('nominee-')
                or not c['run'].endswith('-n3')):
            continue
        # Consolidate length-specific IDs only for equivalent nominated settings.
        name = label(c)
        for n in (32768, 65536, 131072, 262144, 524288, 1048575):
            name = name.replace('-'+str(n)+'-n3', '')
        series[name].append(c)
    for i, (name, values) in enumerate(series.items()):
        values = sorted(values, key=lambda c: c['prompt_tokens'])
        native = values[0]['arm'] != 'mapped'
        color = '#222222' if native else ['#174e72', '#5e896d', '#aa7d45', '#758c9b'][i % 4]
        axes[0].plot([c['prompt_tokens']/1024 for c in values],
                     [c['median_seconds'] for c in values], 's--' if native else 'o-',
                     label=name, color=color, linewidth=1.7)
        for c in values:
            axes[0].annotate(f"{c['median_seconds']:.3f}s (n={c['n']})",
                (c['prompt_tokens']/1024, c['median_seconds']), xytext=(4, 6), textcoords='offset points', fontsize=8)
    axes[0].set(xlabel='Original prompt length (Ki tokens)', ylabel='First-token latency (seconds)',
                title='Measured end-to-end latency · exact routes and native controls')
    axes[0].set_ylim(0, max(c['median_seconds'] for c in cells)*1.15)
    axes[0].set_xticks(sorted({c['prompt_tokens']/1024 for c in cells}))
    axes[0].grid(axis='y', alpha=.2)
    axes[0].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1))
    selected = [c for c in cells if c['arm']=='mapped']
    ticks = []
    for x, c in enumerate(selected):
        bottom = 0
        for j, (key, title) in enumerate(PHASES.items()):
            value = c['representative_phases_seconds'].get(key, 0)
            axes[1].bar(x, value, bottom=bottom, color=COLORS[j],
                        label=title if x == 0 else None, width=.7)
            bottom += value
        axes[1].annotate(f"{c['representative_seconds']:.3f}s", (x,bottom),
                         ha='center', xytext=(0,4), textcoords='offset points', fontsize=8)
        ticks.append(f"{c['prompt_tokens']/1024:g} Ki\n{c['run']}\n{c['mode']} · n={c['n']}")
    axes[1].set_ylim(0, max((c['representative_seconds'] for c in selected), default=1)*1.15)
    axes[1].set_xticks(range(len(ticks)), ticks, rotation=25, ha='right', fontsize=7)
    axes[1].set(ylabel='Actual representative-trial latency (seconds)',
                xlabel='Original prompt length and execution route',
                title='Additive timing components · median-total trial for odd n')
    axes[1].grid(axis='y', alpha=.2)
    axes[1].legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    for extension in ('png','svg'):
        fig.savefig(output.with_suffix('.'+extension), dpi=180, bbox_inches='tight')
    plt.close(fig)
    output.with_suffix('.json').write_text(json.dumps(data, indent=2))
    image = base64.b64encode(output.with_suffix('.png').read_bytes()).decode()
    rows = []
    for c in cells:
        r = c['rows'][0]
        recipe = r.get('recipe') or {}
        ex = r.get('execution', {})
        settings = '/'.join(str(ex.get(role, {}).get('settings', {}).get('max_num_batched_tokens', '?'))
                            for role in ('mini', 'small'))
        speed = c.get('fastest_native_speedup')
        rows.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [
            c['run'],c['arm'],c['prompt_tokens'],c['mode'],c['n'],f"{c['median_seconds']:.4f}",
            f'{speed:.3f}×' if speed is not None else 'unpaired',settings,
            recipe.get('document_tail_tokens', recipe.get('document_tail', '?')),
            recipe.get('recipe_digest','native'),evidence_label(data,c),r.get('measurement_scope','')])+'</tr>')
    text = '''<!doctype html><html lang="en"><meta charset="utf-8"><title>Measured cache-transfer latency · window2</title>
<style>body{font:15px system-ui;margin:32px;color:#252525;max-width:1500px}img{width:100%}table{border-collapse:collapse;font-size:12px}td,th{border-bottom:1px solid #ddd;padding:8px;text-align:left;overflow-wrap:anywhere}td:nth-last-child(2){max-width:180px}p{max-width:1000px}.scroll{overflow:auto}</style>
<h1>Measured cache-transfer latency</h1><p>All lengths are original prompt tokens. Transfer includes allocation, concurrent Mini and native Small auxiliary computation, the native opening, mapping, cache handoff, and the first Small token. Model and mapper startup are excluded. The separate n=1 feasibility run is retained. Each fresh timing client may also pay mapping compilation on its first request; all n=3 samples remain included in the reported median. Concurrent model times are counted once.</p>
<p>Native direct-call controls exclude HTTP transport and therefore provide a stronger speed comparison. Speedups are shown only for identical prompt-hash multisets. The larger Small scheduling variant, bounded Mini variant, and opening reuse are distinct candidates; quality does not transfer automatically between them.</p>'''
    text += f'<img alt="Measured total latency and additive components by original context length" src="data:image/png;base64,{image}">'
    headers = ['Run','Arm','Original tokens','Scope','n','Median seconds','Vs fastest matched native','Mini/Small chunk','Fixed document tail','Recipe SHA-256','Parity / candidate status','Timing boundary']
    text += '<div class="scroll"><table><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr>'+''.join(rows)+'</table></div>'
    text += '<h2>Parity and quality evidence</h2><p>Raw JSON contains complete parity audits, exact checkpoint recipes, all individual timing rows, failures, and any full-budget development answers. A cache parity audit proves state equivalence on its audited prompts; it is not a new benchmark-quality score.</p>'
    text += '<p>Archive status: '+html.escape(str(data.get('archive_status','not supplied')))+'</p></html>'
    output.with_suffix('.html').write_text(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    data = load(a.root)
    receipt = a.root/'archive-receipt.json'
    data['archive_status'] = read(receipt) if receipt.exists() else 'pending; preliminary local evidence'
    render(data, a.output)


if __name__ == '__main__':
    main()
