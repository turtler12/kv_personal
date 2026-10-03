"""Export a scientific figure directly from the frozen H100 audit result."""
import os
from pathlib import Path
import json
import hashlib
os.environ.setdefault('MPLCONFIGDIR', '/tmp/kv-layer-audit-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
source = ROOT / 'retrieved-v1/h100/run-v1/result.json'
result = json.loads(source.read_text())
primary = result['comparisons']['primary_monotone']
assert result['quality_certified'] is False
plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={'width_ratios': [1.12, 1]})
fig.subplots_adjust(top=.82, bottom=.30, left=.065, right=.98, wspace=.25)
fig.suptitle('Phi3 → Granite: layer-mapping audit', fontsize=23, fontweight='bold', y=.96)
fig.text(.5, .89, 'Layer selection is frozen before the 64-article validation comparison', ha='center', fontsize=13)
blue, gray = '#2563eb', '#64748b'
a=axes[0]; x=np.arange(40)
a.plot(x, result['baseline']['source_by_target'], '--', color=gray, lw=2.3, label='Current normalized-depth map')
a.step(x, primary['mapping']['source_by_target'], where='mid', color=blue, lw=2.5, label='Selected order-preserving map')
a.set(xlabel='Granite target layer (zero-based index)', ylabel='Phi3 source layer (zero-based index)', xlim=(-.5,39.5), ylim=(-1,32), title='Which source layer supplies each target layer?')
a.set_yticks([0,8,16,24,31]);a.set_xticks([0,10,20,30,39]);a.grid(axis='y', alpha=.18);a.legend(fontsize=10, loc='upper left',frameon=False)
a=axes[1]; xx=np.arange(2); width=.32
old=[primary[k]['depth_mean_r2'] for k in ('k','v')];new=[primary[k]['mapped_mean_r2'] for k in ('k','v')]
for pos,values,color,label in ((xx-width/2,old,gray,'Current normalized-depth map'),(xx+width/2,new,blue,'Selected order-preserving map')):
 bars=a.bar(pos,values,width,color=color,label=label)
 for bar,value in zip(bars,values):
  a.text(bar.get_x()+bar.get_width()/2,value+(.012 if value>=0 else -.012),f'{value:.3f}',ha='center',va='bottom' if value>=0 else 'top',fontsize=12,fontweight='bold')
a.axhline(0,color=gray,lw=.7);a.set_xticks(xx, ['Keys\n34 informative target layers','Values\n40 target layers'])
a.set(ylabel='Mean article-level prediction R² (unitless)',ylim=(-.09,.45),title='Validation prediction improves; values remain difficult')
a.grid(axis='y',alpha=.18);a.set_axisbelow(True)
parts=[]
for name,key in [('Keys','k'),('Values','v')]:
 c=primary[key];ci=c['paired_document_bootstrap']
 parts.append(f"{name}: ΔR² +{c['delta']:.3f}  (paired 95% CI {ci['lower']:.3f}–{ci['upper']:.3f})")
fig.text(.61,.15,'\n'.join(parts),ha='left',fontsize=10,color='#334155',linespacing=1.6)
fig.text(.065,.095,'Source: completed H100 audit v2 · 2 Oct 2026 UTC · 32 fit / 32 selection / 64 validation articles',fontsize=10,color='#475569')
fig.text(.065,.06,'Previously exposed TRAIN articles; held out only from this probe. FP16 checkpoint load → FP32 execution.',fontsize=10,color='#475569')
fig.text(.065,.025,'Six zero-key target layers have undefined R² and are excluded from key means. No answer-quality or route certification.',fontsize=10,color='#475569')
fig.savefig(ROOT/'layer-mapping-result-v1.png',dpi=170,facecolor='white')
fig.savefig(ROOT/'layer-mapping-result-v1.svg',facecolor='white')
summary={'result_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'primary_mapping':primary['mapping'],'baseline':result['baseline'],'quality_certified':False,'metrics':{k:{n:primary[k][n] for n in ['mapped_mean_r2','depth_mean_r2','delta','paired_document_bootstrap']} for k in ['k','v']}}
(ROOT/'figure-source-v1.json').write_text(json.dumps(summary,indent=2)+'\n')
print(ROOT/'layer-mapping-result-v1.png')
