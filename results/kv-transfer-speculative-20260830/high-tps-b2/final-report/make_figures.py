#!/usr/bin/env python3
"""Generate exactly three deterministic, dependency-free SVG paper figures."""
import html,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
OUT=HERE/"figures"
COLORS=["#4477AA","#EE7733","#333333"]
ARMS=["native_draft_greedy","mapped_cache_approximate_speculative","native_target_greedy"]

def svg_start(title,ylabel):
 return [f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="520" viewBox="0 0 900 520">','<rect width="900" height="520" fill="white"/>',f'<title>{html.escape(title)}</title>','<style>text{font-family:Arial,Helvetica,sans-serif;fill:#111}.title{font-size:20px;font-weight:bold}.axis{font-size:14px}.label{font-size:15px}.value{font-size:14px;font-weight:bold}.grid{stroke:#d8d8d8;stroke-width:1}.base{stroke:#222;stroke-width:1.5}</style>',f'<text x="450" y="32" text-anchor="middle" class="title">{html.escape(title)}</text>',f'<text x="18" y="260" text-anchor="middle" class="axis" transform="rotate(-90 18 260)">{html.escape(ylabel)}</text>']
def bars(title,ylabel,labels,values,path,decimals=1):
 s=svg_start(title,ylabel); left,bottom,top=95,440,65; maxv=max(values)*1.18
 for i in range(6):
  v=maxv*i/5; y=bottom-(bottom-top)*i/5; s += [f'<line x1="{left}" y1="{y:.1f}" x2="855" y2="{y:.1f}" class="grid"/>',f'<text x="85" y="{y+5:.1f}" text-anchor="end" class="axis">{v:.{decimals}f}</text>']
 s.append(f'<line x1="{left}" y1="{bottom}" x2="855" y2="{bottom}" class="base"/>')
 width=150; gap=(760-len(values)*width)/(len(values)+1)
 for i,(lab,v) in enumerate(zip(labels,values)):
  x=left+gap*(i+1)+width*i; h=(bottom-top)*v/maxv; y=bottom-h
  s += [f'<rect x="{x:.1f}" y="{y:.1f}" width="{width}" height="{h:.1f}" fill="{COLORS[i%len(COLORS)]}"/>',f'<text x="{x+width/2:.1f}" y="{y-9:.1f}" text-anchor="middle" class="value">{v:.{decimals}f}</text>',f'<text x="{x+width/2:.1f}" y="468" text-anchor="middle" class="label">{html.escape(lab)}</text>']
 s.append('</svg>'); path.write_text('\n'.join(s)+'\n')
def paired(summary,path):
 m=summary['headline']['arms']['mapped_cache_approximate_speculative']; a=m['comparison_to_native_8b']['paired_latency_ratio']['per_prompt']; b=m['comparison_to_native_32b']['paired_latency_ratio']['per_prompt']
 s=svg_start('Paired mapped latency ratios by prompt','Reference latency / mapped latency'); left,bottom,top=95,440,65; maxv=1.9
 for i in range(5):
  v=maxv*i/4; y=bottom-(bottom-top)*i/4; s += [f'<line x1="{left}" y1="{y:.1f}" x2="855" y2="{y:.1f}" class="grid"/>',f'<text x="85" y="{y+5:.1f}" text-anchor="end" class="axis">{v:.1f}</text>']
 y1=bottom-(bottom-top)/maxv; s.append(f'<line x1="{left}" y1="{y1:.1f}" x2="855" y2="{y1:.1f}" stroke="#111" stroke-dasharray="6 5"/>')
 for i in range(8):
  x=130+i*90
  for val,c,dx in [(a[i],COLORS[0],-8),(b[i],COLORS[2],8)]:
   y=bottom-(bottom-top)*val/maxv; s.append(f'<circle cx="{x+dx}" cy="{y:.1f}" r="6" fill="{c}"/>')
  s.append(f'<text x="{x}" y="466" text-anchor="middle" class="axis">P{i}</text>')
 s += ['<circle cx="295" cy="495" r="6" fill="#4477AA"/><text x="308" y="500" class="axis">vs native 8B</text>','<circle cx="485" cy="495" r="6" fill="#333333"/><text x="498" y="500" class="axis">vs native 32B BF16</text>','</svg>']; path.write_text('\n'.join(s)+'\n')
def main():
 s=json.loads((HERE/'summary.json').read_text()); h=s['headline']['arms']; labels=[h[a]['display_name'].replace('Native 32B','Native 32B BF16') for a in ARMS]
 OUT.mkdir(exist_ok=True)
 for old in OUT.glob('*'): old.unlink()
 bars('BF16 confirmation: end-to-end throughput','Effective tokens/s',labels,[h[a]['effective_tps']['median'] for a in ARMS],OUT/'figure1_throughput.svg',1)
 bars('BF16 confirmation: target-model NLL','Mean per-token NLL (lower is better)',labels,[h[a]['target_nll']['mean'] for a in ARMS],OUT/'figure2_target_nll.svg',3)
 paired(s,OUT/'figure3_paired_latency.svg')
 print('wrote exactly 3 SVG figures')
if __name__=='__main__': main()
