#!/usr/bin/env python3
"""Write exactly three deterministic, dependency-free 900x520 SVGs."""
import html
import json
import shutil
from pathlib import Path
H=Path(__file__).resolve().parent; O=H/'figures'; W,HH=900,520
BLUE,ORANGE,GRAY='#356a9a','#d8792d','#333333'
def esc(x): return html.escape(str(x))
def start(title,subtitle,ylabel):
 return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{HH}" viewBox="0 0 {W} {HH}">','<rect width="900" height="520" fill="#fff"/>',f'<title>{esc(title)}</title>','<style>text{font-family:Arial,Helvetica,sans-serif;fill:#171717}.t{font-size:20px;font-weight:600}.s{font-size:12px;fill:#555}.a{font-size:12px}.l{font-size:14px}.g{stroke:#ddd;stroke-width:1}.x{stroke:#222;stroke-width:1.2}.ci{stroke-width:2}</style>',f'<text x="450" y="28" text-anchor="middle" class="t">{esc(title)}</text>',f'<text x="450" y="48" text-anchor="middle" class="s">{esc(subtitle)}</text>',f'<text x="18" y="270" text-anchor="middle" class="l" transform="rotate(-90 18 270)">{esc(ylabel)}</text>']
def axes(s,ymin,ymax,fmt='{:.2f}'):
 for i in range(6):
  v=ymin+(ymax-ymin)*i/5; y=440-350*i/5
  s += [f'<line x1="85" y1="{y}" x2="865" y2="{y}" class="g"/>',f'<text x="76" y="{y+4}" text-anchor="end" class="a">{fmt.format(v)}</text>']
 s.append('<line x1="85" y1="440" x2="865" y2="440" class="x"/>')
def ypx(v,lo,hi): return 440-350*(v-lo)/(hi-lo)
def lineplot(summary,path):
 pts=summary['task_quality']['selection_curve']; lo=min(min(p[k] for p in pts) for k in ('mapped_accuracy','native_source_accuracy','native_target_accuracy'))-.03; hi=max(max(p[k] for p in pts) for k in ('mapped_accuracy','native_source_accuracy','native_target_accuracy'))+.03
 s=start('Fixed-width task accuracy vs repair tokens','Selection datasets only; 128 multiple-choice cases per point','Accuracy'); axes(s,lo,hi)
 specs=[('native_source_accuracy','Native source',BLUE),('mapped_accuracy','Mapped',ORANGE),('native_target_accuracy','Native target',GRAY)]
 for key,label,color in specs:
  xy=[(130+i*690/(len(pts)-1),ypx(p[key],lo,hi)) for i,p in enumerate(pts)]; s.append('<polyline fill="none" stroke="%s" stroke-width="2.5" points="%s"/>'%(color,' '.join(f'{x:.1f},{y:.1f}' for x,y in xy)))
  for x,y in xy:s.append(f'<circle cx="{x}" cy="{y:.1f}" r="4" fill="{color}"/>')
 for i,p in enumerate(pts):s.append(f'<text x="{130+i*690/(len(pts)-1):.1f}" y="462" text-anchor="middle" class="a">{p["repair_tokens"]}</text>')
 s += ['<text x="475" y="490" text-anchor="middle" class="l">Repaired suffix tokens</text>']+[f'<line x1="{235+i*190}" y1="505" x2="{255+i*190}" y2="505" stroke="{c}" stroke-width="3"/><text x="{262+i*190}" y="509" class="a">{esc(l)}</text>' for i,(_,l,c) in enumerate(specs)]+['</svg>']; path.write_text('\n'.join(s)+'\n')
def operating(summary,path):
 arms=summary['long_context']['arms']; q=summary['task_quality']['strict_final']['overall']
 specs=[('native_draft_greedy','native_8b','Native 4B',BLUE),('mapped_cache_approximate_speculative','mapped_32b_fp8','Mapped 4B→32B',ORANGE),('native_target_greedy','native_32b_fp8','Native 32B',GRAY)]
 points=[(q[qk]['accuracy']*100,arms[ak]['effective_tps']['median_of_prompt_medians'],label,color) for ak,qk,label,color in specs]
 xmin=min(x for x,_,_,_ in points)-3; xmax=max(x for x,_,_,_ in points)+3; ymin=0; ymax=max(y for _,y,_,_ in points)*1.18
 s=start('Quality–throughput operating points','Accuracy and throughput use separate datasets; this is not a paired frontier','Long-context throughput (tokens/s)'); axes(s,ymin,ymax,fmt='{:.0f}')
 for i in range(6):
  v=xmin+(xmax-xmin)*i/5; x=85+780*i/5
  s += [f'<line x1="{x}" y1="90" x2="{x}" y2="440" class="g"/>',f'<text x="{x}" y="462" text-anchor="middle" class="a">{v:.0f}</text>']
 s.append('<text x="475" y="490" text-anchor="middle" class="l">Strict-final task accuracy (%)</text>')
 offsets=[(-6,-12),(-6,-12),(-6,20)]
 for (acc,tps,label,color),(dx,dy) in zip(points,offsets):
  x=85+780*(acc-xmin)/(xmax-xmin); y=ypx(tps,ymin,ymax)
  s += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{color}" stroke="#fff" stroke-width="1.5"/>',f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" text-anchor="end" class="a">{esc(label)}</text>']
 s.append('</svg>'); path.write_text('\n'.join(s)+'\n')
def latency(summary,path):
 m=summary['long_context']['arms']['mapped_cache_approximate_speculative']; comps=[('vs_native_source','vs native source',BLUE),('vs_native_target','vs native target',GRAY)]; vals=[m[k]['latency_speedup']['geometric_mean'] for k,_,_ in comps]; cis=[m[k]['latency_speedup']['bootstrap_ci'] for k,_,_ in comps]; hi=max([c['high'] for c in cis]+[1.1])*1.12
 s=start('Paired long-context latency speedups','Reference latency / mapped latency; 95% prompt-cluster bootstrap CI','Speedup (×)'); axes(s,0,hi,fmt='{:.1f}')
 y=ypx(1,0,hi); s.append(f'<line x1="85" y1="{y:.1f}" x2="865" y2="{y:.1f}" stroke="#777" stroke-dasharray="5 4"/>')
 for i,((_,label,color),v,ci) in enumerate(zip(comps,vals,cis)):
  x=300+i*300; yl,yh=ypx(ci['low'],0,hi),ypx(ci['high'],0,hi); yy=ypx(v,0,hi)
  s += [f'<line x1="{x}" y1="{yl:.1f}" x2="{x}" y2="{yh:.1f}" stroke="{color}" class="ci"/>',f'<line x1="{x-9}" y1="{yl:.1f}" x2="{x+9}" y2="{yl:.1f}" stroke="{color}" class="ci"/>',f'<line x1="{x-9}" y1="{yh:.1f}" x2="{x+9}" y2="{yh:.1f}" stroke="{color}" class="ci"/>',f'<circle cx="{x}" cy="{yy:.1f}" r="6" fill="{color}"/>',f'<text x="{x}" y="466" text-anchor="middle" class="l">{esc(label)}</text>',f'<text x="{x}" y="{yy-12:.1f}" text-anchor="middle" class="a">{v:.2f}×</text>']
 s.append('</svg>'); path.write_text('\n'.join(s)+'\n')
def main():
 p=H/'summary.json'
 if not p.is_file(): raise SystemExit('BLOCKED: summary.json absent; run analyze.py after mandatory artifacts arrive')
 d=json.loads(p.read_text()); shutil.rmtree(O,ignore_errors=True); O.mkdir()
 lineplot(d,O/'01_task_accuracy.svg'); operating(d,O/'02_operating_point.svg'); latency(d,O/'03_latency_speedup.svg')
 print('wrote exactly 3 deterministic 900x520 SVGs')
if __name__=='__main__':main()
