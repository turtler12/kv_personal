"""Build a local, self-contained reader for published Mini, Small and transferred answers."""

import argparse
import gzip
import json
from base64 import b64encode
from collections import Counter
from pathlib import Path

CANDIDATES = {
    "aux17-mixed-tail1024": "17-layer Small-assisted transfer, fixed native tail",
    "compact-value-quality100": "Mini value correction on a fixed compressed prefix",
}

ROLES = {"mini": "small", "small": "big", "transfer": "mapped"}

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Inkling · Paired answers</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f9faf9;color:#202b32;font:15px/1.5 -apple-system,BlinkMacSystemFont,Arial,sans-serif}main{margin:0 auto;max-width:1600px;padding:28px clamp(14px,3vw,48px)}h1{font:600 clamp(26px,4vw,42px)/1.1 Georgia,serif;margin:0 0 8px}h2{font-size:17px;margin:0 0 8px}p{margin:5px 0}header{border-bottom:1px solid #cdd6db;padding:5px 0 18px}.muted,.meta{color:#465f70}.toolbar{display:flex;gap:12px 20px;align-items:end;flex-wrap:wrap;margin:20px 0}.toolbar label{display:flex;flex-direction:column;font-size:12px;font-weight:600;gap:4px}.toolbar select,.toolbar input,button{font:inherit;color:inherit;background:white;border:1px solid #b3c0c7;padding:7px 9px;border-radius:5px}.toolbar input{min-width:220px}button{cursor:pointer;padding:6px 11px}button:disabled{opacity:.35;cursor:default}.pager{display:flex;align-items:center;gap:12px;margin:12px 0}.question{padding:18px 0;border-top:1px solid #ccd6dc}.q,.body,pre{white-space:pre-wrap;overflow-wrap:anywhere}.q{font-size:16px;max-height:34vh;overflow-y:auto}.gold{padding:8px 12px;background:#eef2f2;border-left:3px solid #a8b9bf;margin:10px 0}.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:15px}.panel{background:white;border:1px solid #d3dde2;border-top:5px solid var(--arm);border-radius:5px;padding:14px;align-self:start}.panel:nth-child(1){--arm:#a3cbdc}.panel:nth-child(2){--arm:#175d81}.panel:nth-child(3){--arm:#568168}.score{font-variant-numeric:tabular-nums;font-weight:600}.body{margin:10px 0;max-height:65vh;overflow-y:auto}details{border-top:1px solid #e1e6e8;margin-top:8px;padding-top:8px}summary{cursor:pointer;color:#31576c}pre{font:13px/1.5 ui-monospace,monospace;max-height:55vh;overflow-y:auto}.meta{font-size:13px}.empty{font-style:italic;color:#6b4f38}a{color:#175d81}@media(max-width:850px){.panels{grid-template-columns:1fr}.body{max-height:45vh}}
</style><main><header><h1>Paired benchmark answers</h1><p id="status">Loading answers…</p></header>
<div class="toolbar"><label>Benchmark<select id="task"></select></label><label>Flag<select id="flag"></select></label><label>Search question or ID<input id="search" type="search" placeholder="Search"></label></div>
<div class="pager"><button id="back" aria-label="Previous question">Previous</button><span id="position"></span><button id="next" aria-label="Next question">Next</button></div>
<section id="item" aria-live="polite"></section><p class="meta"><a href="paired.jsonl">Full paired JSONL and provenance</a></p></main>
<script id="data" type="text/plain">PAYLOAD</script><script>
'use strict';
const $=x=>document.getElementById(x), el=(name,cls,txt)=>{let e=document.createElement(name);if(cls)e.className=cls;if(txt!==undefined)e.textContent=String(txt);return e};
const names={mini:'Native Mini',small:'Native Small',transfer:'Mini → Small'}, readable=x=>x.replaceAll('_',' ');let rows=[], view=[],cursor=0;
function options(id,first,items){let select=$(id);select.append(new Option(first,''));items.forEach(x=>select.append(new Option(readable(x),x)))}
function detail(parent,label,text){const node=el('details');node.append(el('summary','',label),el('pre','',text));parent.append(node)}
function panel(arm,a){let p=el('article','panel');p.append(el('h2','',names[arm]));let score=a.score==null?'unscored':Number(a.score).toLocaleString(undefined,{maximumFractionDigits:4});p.append(el('div','score','Score '+score));let parts=[];if(a.tokens!=null)parts.push(a.tokens+' generated tokens');if(a.finish)parts.push(a.finish==='length'?'token limit reached':a.finish);p.append(el('div','meta',parts.join(' · ')));
if(a.answer)p.append(el('div','body',a.answer));else if(a.prediction!=null)p.append(el('div','body','Predicted option index '+a.prediction));else p.append(el('div','body empty','No final answer recorded.'));
if(a.options!=null)detail(p,'Option scores',JSON.stringify(a.options,null,2));if(a.raw)detail(p,'Full model output',a.raw);return p}
function render(){let root=$('item');root.replaceChildren();$('back').disabled=cursor<=0;$('next').disabled=cursor+1>=view.length;
if(!view.length){$('position').textContent='0 matches';root.append(el('p','','No questions match these filters.'));return}
let r=view[cursor];$('position').textContent=(cursor+1)+' of '+view.length;let q=el('section','question');q.append(el('div','meta',r.uid+' · '+r.tokens.toLocaleString()+' input tokens'),el('h2','','Question'),el('div','q',r.question),el('div','gold','Reference answer: '+r.gold));
if(r.route)q.append(el('p','meta',readable(r.route)+' · '+r.receiver_tokens.toLocaleString()+' receiver tokens'));if(r.flags.length)q.append(el('p','meta',r.flags.map(readable).join(' · ')));root.append(q);let deck=el('div','panels');Object.keys(names).forEach(k=>deck.append(panel(k,r.answers[k])));root.append(deck)}
function filter(){let t=$('task').value,f=$('flag').value,s=$('search').value.toLowerCase().trim();view=rows.filter(r=>(!t||r.dataset===t)&&(!f||r.flags.includes(f))&&(!s||(r.question+' '+r.uid).toLowerCase().includes(s)));cursor=0;render()}
async function start(){let bytes=Uint8Array.from(atob($('data').textContent),c=>c.charCodeAt(0));rows=JSON.parse(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text());let tasks=[...new Set(rows.map(r=>r.dataset))].sort();options('task','All benchmarks',tasks);options('flag','All questions',[...new Set(rows.flatMap(r=>r.flags))].sort());$('status').textContent=rows.length.toLocaleString()+' scored questions across '+tasks.length+' benchmarks · ROUTE_TITLE';['task','flag','search'].forEach(x=>$(x).addEventListener('input',filter));$('next').onclick=()=>{cursor++;render()};$('back').onclick=()=>{cursor--;render()};filter()}start().catch(e=>{$('status').textContent='Could not open this snapshot: '+e.message});
</script></html>"""


def build(source, output):
    rows = []
    counts = Counter()
    candidate = None
    for line in source.open():
        r = json.loads(line)
        if candidate is None:
            candidate = r["candidate_id"]
        assert candidate in CANDIDATES and candidate == r["candidate_id"]
        original = r["original_input_ids_sha256"]
        transform = r.get("input_transformation")
        receiver = original
        if transform is not None:
            assert transform["original_input_ids_sha256"] == original and transform["route"] == r["execution_route"]
            assert r["answers"]["mapped"]["original_input_ids_sha256"] == original
            receiver = transform["receiver_input_ids_sha256"]
        answers = {}
        for role, k in ROLES.items():
            a = r["answers"][k]
            assert a["input_ids_sha256"] == (receiver if role == "transfer" else original)
            answers[role] = dict(
                score=a["score"],
                answer=a["answer_raw"],
                raw=a.get("raw_output_text"),
                tokens=a["gen_tokens"],
                finish=a.get("finish"),
                options=a.get("options"),
                prediction=a.get("prediction_index"),
            )
        dataset = r["dataset"].split("@", 1)[0]
        rows.append(
            dict(
                uid=r["uid"],
                dataset=dataset,
                question=r["question"],
                gold=r["gold"],
                tokens=r["prompt_tokens"],
                flags=r["flags"],
                route=r.get("execution_route"),
                receiver_tokens=transform["receiver_prompt_tokens"] if transform else None,
                answers=answers,
            )
        )
        counts[dataset] += 1
    assert len(rows) == len({r["uid"] for r in rows}) and all(n <= 100 for n in counts.values())
    packed = gzip.compress(
        json.dumps(rows, separators=(",", ":"), ensure_ascii=False).encode(), compresslevel=6, mtime=0
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".html.tmp")
    tmp.write_text(
        PAGE.replace("ROUTE_TITLE", CANDIDATES.get(candidate, "awaiting scored answers")).replace(
            "PAYLOAD", b64encode(packed).decode()
        )
    )
    tmp.replace(output)
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paired", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    print(dict(build(a.paired, a.output)))
