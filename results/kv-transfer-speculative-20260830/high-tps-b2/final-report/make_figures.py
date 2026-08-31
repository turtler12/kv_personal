#!/usr/bin/env python3
"""Write exactly three deterministic, dependency-free 900x520 SVGs."""
import html,json,math,shutil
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
  xy=[(130+i*210,ypx(p[key],lo,hi)) for i,p in enumerate(pts)]; s.append('<polyline fill="none" stroke="%s" stroke-width="2.5" points="%s"/>'%(color,' '.join(f'{x},{y:.1f}' for x,y in xy)))
  for x,y in xy:s.append(f'<circle cx="{x}" cy="{y:.1f}" r="4" fill="{color}"/>')
 for i,p in enumerate(pts):s.append(f'<text x="{130+i*210}" y="462" text-anchor="middle" class="a">{p["repair_tokens"]}</text>')
 s += ['<text x="475" y="490" text-anchor="middle" class="l">Repaired suffix tokens</text>']+[f'<line x1="{235+i*190}" y1="505" x2="{255+i*190}" y2="505" stroke="{c}" stroke-width="3"/><text x="{262+i*190}" y="509" class="a">{esc(l)}</text>' for i,(_,l,c) in enumerate(specs)]+['</svg>']; path.write_text('\n'.join(s)+'\n')
def operating(summary,path):
 pts=summary['task_quality']['selection_curve']; arms=summary['long_context']['arms']; mapped=arms['mapped_cache_approximate_speculative']; tps=mapped['effective_tps']['median_of_prompt_medians']; acc=summary['task_quality']['strict_final']['overall']['mapped_32b_fp8']['accuracy']
 s=start('Quality and throughput operating point','Accuracy and throughput are from separate datasets and are not paired','Normalized display coordinates')
 s += ['<rect x="105" y="100" width="315" height="310" fill="#f7f7f7" stroke="#ccc"/>','<rect x="480" y="100" width="315" height="310" fill="#f7f7f7" stroke="#ccc"/>',f'<text x="262" y="145" text-anchor="middle" class="l">Strict-final task accuracy</text><text x="262" y="260" text-anchor="middle" class="t">{acc:.3f}</text>',f'<text x="637" y="145" text-anchor="middle" class="l">Long-context effective throughput</text><text x="637" y="260" text-anchor="middle" class="t">{tps:.2f} tok/s</text>','<text x="450" y="465" text-anchor="middle" class="s">Two independent measurements shown side by side. No joint frontier or correlation is claimed.</text>','</svg>']; path.write_text('\n'.join(s)+'\n')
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
