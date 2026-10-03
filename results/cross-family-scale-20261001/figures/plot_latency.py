"""Reproduce measured 14B latency allocation and paired relative timings."""
from pathlib import Path
import hashlib
import json
import os
import statistics

OUT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(OUT / '.mpl-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

RUN = OUT.parent / 'remote-evidence/campaign-v2/14b-full'
RAW = RUN / 'heldout.jsonl'
BENCH = RUN / 'benchmark/rows.jsonl'
rows = [json.loads(line) for line in RAW.read_text().splitlines()]
bench = [json.loads(line) for line in BENCH.read_text().splitlines()]
indexed = {(r['case'], r['repeat'], r['arm']): r for r in bench}
assert len(rows) == 6144 and len(indexed) == len(bench) == 384
keys = ['source_prefill','qwen_suffix','learned_translation','alignment','target_cache_construction','other']
colors = ['#245E91','#8AB6D6','#BC6B1D','#DBAA69','#F2D9B8','#D8DADC']
labels = ['Llama prefill','Qwen question pass','Learned translation','Alignment + RoPE removal','Qwen cache construction','Other overhead']
means = {}
relative = []
for bucket in [128,256,512,1024]:
    mapped = [r for r in rows if r['bucket']==bucket and r['arm']=='mapped']
    native = [r for r in rows if r['bucket']==bucket and r['arm']=='native']
    assert len(mapped)==len(native)==192
    components=[]
    for row in mapped:
        stage=row['stage_ms']
        # Exclude the duplicate learned_translation_and_target_cache subtotal.
        values={k:stage[k] for k in ['source_prefill','qwen_suffix','learned_translation','target_cache_construction']}
        values['alignment']=sum(stage[k] for k in ['tokenize_alignment','inverse_rope_pool','source_to_mapper'])
        values['other']=row['total_first_logit_ms']-sum(values.values())
        assert values['other']>=0
        assert np.isclose(sum(values.values()),row['total_first_logit_ms'])
        components.append(values)
    means[bucket]={'components_ms':{k:statistics.mean(v[k] for v in components) for k in keys},
                   'mapped_total_ms':statistics.mean(r['total_first_logit_ms'] for r in mapped),
                   'native_total_ms':statistics.mean(r['total_first_logit_ms'] for r in native)}
    native_runs=[r for r in bench if r['bucket']==bucket and r['arm']=='native']
    ratios=[indexed[r['case'],r['repeat'],'mapped']['total_first_logit_ms']/r['total_first_logit_ms'] for r in native_runs]
    assert len(ratios)==48
    relative.append({'tokens':bucket,'pairs':len(ratios),'median_ratio':statistics.median(ratios),
                     'q25':float(np.quantile(ratios,.25)),'q75':float(np.quantile(ratios,.75)),
                     'median_native_ms':statistics.median(r['total_first_logit_ms'] for r in native_runs),
                     'median_mapped_ms':statistics.median(indexed[r['case'],r['repeat'],'mapped']['total_first_logit_ms'] for r in native_runs)})
data={'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [RAW,BENCH]},
      'selected_checkpoint_step':256,'instrumented_stage_means':means,'paired_relative_latency':relative,
      'notes':['Stage means and end-to-end medians are separate measurements; do not force them to match.',
               'Instrumented means include stage synchronization. Paired totals synchronize only at outer boundaries.',
               'IQR whiskers describe variability across repeated timings; not a confidence interval.',
               'Models resident on two shared H100 GPUs. BF16 language models; FP32 translator.',
               'Context consists of eight synthetic facts plus neutral filler. Token labels are nominal receiver prefix lengths.',
               'Native first forward includes prefix and question. Translated path includes fresh Llama prefill and Qwen question.']}
(OUT/'latency-data.json').write_text(json.dumps(data,indent=2)+'\n')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelsize':11,
 'axes.linewidth':.8,'axes.edgecolor':'#505050','text.color':'#242424','axes.labelcolor':'#242424',
 'xtick.color':'#333333','ytick.color':'#333333','svg.fonttype':'none'})
fig=plt.figure(figsize=(9.7,10.2))
a=fig.add_axes([.19,.60,.76,.22]);b=fig.add_axes([.19,.16,.76,.24])
fig.text(.065,.972,'Llama 3.1 8B → Qwen3 14B: where the time goes',fontsize=17,fontweight='semibold',va='top')
fig.text(.065,.936,'Measured time to first logits · both models resident · selected checkpoint: step 256',fontsize=10.4,color='#626262')

a.set_title('A  Time allocation at 1,024 tokens',loc='left',fontweight='semibold',pad=28)
a.text(0,1.025,'Instrumented means; labels = ms and share of translated total',transform=a.transAxes,fontsize=9.1,color='#606060')
values=means[1024]['components_ms'];total=means[1024]['mapped_total_ms'];native=means[1024]['native_total_ms']
a.barh(1,native,height=.48,color='#464C53',zorder=3)
a.text(native/2,1,f'{native:.1f} ms',ha='center',va='center',color='white',fontsize=12)
left=0
for i,(key,color) in enumerate(zip(keys,colors)):
    value=values[key]
    a.barh(0,value,left=left,height=.62,color=color,linewidth=0,zorder=3)
    if value>10:
        a.text(left+value/2,0,f'{value:.1f}\n{100*value/total:.0f}%',ha='center',va='center',fontsize=10.2,
               color='white' if i in (0,2) else '#242424',linespacing=1.65)
    elif value>3:
        a.text(left+value/2,0,f'{value:.1f}',ha='center',va='center',fontsize=9.1)
    left+=value
assert np.isclose(left,total)
a.text(total+1.3,0,f'{total:.1f}\nms',ha='left',va='center',fontsize=11,fontweight='semibold')
a.axvline(native,color='#464C53',linestyle=(0,(4,3)),lw=1,zorder=2)
a.set_yticks([0,1],['Translated\ncache','Native\nQwen'])
a.set_ylabel('Inference path',labelpad=8)
a.set_ylim(-.74,1.63);a.set_xlim(0,120);a.set_xticks([0,20,40,60,80,100,120]);a.set_xlabel('First-logit latency (ms)',labelpad=9)
a.grid(axis='x',color='#E3E3E3',lw=.7,zorder=0);a.set_axisbelow(True)
a.spines[['top','right','left']].set_visible(False);a.tick_params(axis='y',length=0)
a.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,labels)],loc='upper left',bbox_to_anchor=(-.16,-.26),
         ncol=3,frameon=False,fontsize=9.2,columnspacing=1.3,handlelength=1.15,handletextpad=.55)

b.set_title('B  Total latency relative to native',loc='left',fontweight='semibold',pad=28)
b.text(0,1.025,'Separate end-to-end benchmark; median and IQR',transform=b.transAxes,fontsize=9.1,color='#606060')
x=np.arange(4);y=np.array([r['median_ratio'] for r in relative]);low=np.array([r['q25'] for r in relative]);high=np.array([r['q75'] for r in relative])
b.errorbar(x,y,yerr=[y-low,high-y],fmt='o-',color='#245E91',lw=1.7,markersize=6,capsize=4,zorder=3)
for xx,yy in zip(x,y):b.annotate(f'{yy:.2f}×',(xx,yy),xytext=(0,12),textcoords='offset points',ha='center',fontsize=11,fontweight='medium')
b.axhline(1,color='#464C53',linestyle=(0,(4,3)),lw=1.1)
b.text(1.5,1.075,'Native Qwen = 1×',ha='center',fontsize=10,color='#464C53')
b.set_xlim(-.27,3.27);b.set_ylim(0,2.7);b.set_xticks(x,['128','256','512','1,024']);b.set_yticks([0,.5,1,1.5,2,2.5])
b.set_ylabel('Translated / native latency (×)',labelpad=10)
b.set_xlabel('Nominal Qwen prefix length (tokens)',labelpad=9)
b.grid(axis='y',color='#E3E3E3',lw=.7,zorder=0);b.set_axisbelow(True);b.spines[['top','right']].set_visible(False)
b.text(.98,.08,'1,024 tokens: 102 ms vs 66 ms · 54% slower',transform=b.transAxes,ha='right',va='bottom',fontsize=10.5)
fig.text(.065,.055,'A: 192 held-out prefixes. B: 16 prefixes × 3 paired runs/length; IQR whiskers are not confidence intervals.',fontsize=9,color='#626262')
fig.text(.065,.030,'Stage means and boundary-only medians are separate measurements. Shared H100s; BF16 models, FP32 mapper.',fontsize=9,color='#626262')
for extension in ['png','svg','pdf']:
    fig.savefig(OUT/f'latency-breakdown-14b.{extension}',dpi=210,facecolor='white')
plt.close(fig)
print(json.dumps({'instrumented_1024':means[1024],'paired':relative},indent=2))
