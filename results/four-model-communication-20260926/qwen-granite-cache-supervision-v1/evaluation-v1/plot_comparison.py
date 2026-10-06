"""Plot the accepted, fixed cache-supervision comparison without rerunning models."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
source = root / 'comparison-v1.json'
raw = source.read_bytes()
assert hashlib.sha256(raw).hexdigest() == '6c1cd2e5e5faac61d64ecee5a8cbdd08d661edc45f4f5b513db715501d88332b'
data = json.loads(raw)
review = json.loads((root / 'comparison-independent-review-v1.json').read_bytes())
assert review['approved'] and review['comparison']['sha256'] == hashlib.sha256(raw).hexdigest()
assert data['classification'] == 'CACHE_SUPERVISION_NOT_SUPPORTED'
keys = ['approximately-256', 'approximately-512']
base, candidate = data['baseline'], data['candidate']
colors = ['#2262A6', '#AD5725']
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False})
fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.1), gridspec_kw={'width_ratios':[1,1,0.83]})
x = np.arange(2)
for ax, metric, title, ylabel in zip(axes[:2], ['mean_mapped_native_kl','mean_mapped_nll_delta'], ['Distribution mismatch','Continuation loss above native'], ['Mean KL (nats; lower is better)','Mean NLL difference (nats/token)'], strict=True):
    for index, (label, color, offset) in enumerate(zip([base,candidate],colors,[-.18,.18],strict=True)):
        values = [data['buckets'][key]['candidates'][label][metric] for key in keys]
        bars = ax.bar(x+offset, values, width=.32, color=color, label=['Pure KL','KL + 0.02 cache MSE'][index], zorder=3)
        ax.bar_label(bars, labels=[f'{v:.4f}' for v in values], padding=5, fontsize=10)
    ax.axhline(.02, color='#555555', ls='--', lw=1.2, label='Absolute reference: 0.02')
    ax.set_xticks(x, ['~256','~512'])
    ax.set_xlabel('Prefix token bucket')
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight='bold', pad=12)
    ax.set_ylim(0, max(p.get_height() for p in ax.patches)*1.19)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.16)
ax = axes[2]
wins = [data['buckets'][key]['paired_kl_improvements'] for key in keys]
bars = ax.bar(x,wins,width=.5,color='#AD5725',zorder=3)
ax.bar_label(bars,labels=[f'{v}/32' for v in wins],padding=5)
ax.axhline(20,color='#555555',ls='--',lw=1.2)
ax.text(.5,20.6,'Required: 20/32',ha='center',fontsize=10,color='#555555')
ax.set_ylim(0,32);ax.set_yticks([0,8,16,24,32]);ax.set_xticks(x,['~256','~512'])
ax.set_xlabel('Prefix token bucket');ax.set_ylabel('Cases with lower KL than control')
ax.set_title('Treatment wins',fontweight='bold',pad=12)
ax.set_axisbelow(True);ax.grid(axis='y',alpha=.16)
fig.suptitle('Qwen3 → Granite: cache supervision did not improve held-out fidelity',fontsize=16,fontweight='bold',y=.98)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.07),ncol=3,frameon=False,fontsize=10)
fig.text(.5,.028,'64 held-out cases • 960 matched updates per arm • controls and native parity passed • no route qualification or speed claim',ha='center',fontsize=9,color='#555555')
fig.subplots_adjust(top=.80,bottom=.24,left=.065,right=.985,wspace=.36)
for extension in ['png','pdf']:
    output=root/f'comparison-v1.{extension}'
    if output.exists():raise FileExistsError(output)
    fig.savefig(output,dpi=180,facecolor='white')
    print(output)
