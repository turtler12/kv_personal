"""Build a cited inventory and figure from existing cross-model KV-transfer runs.

No model execution. Missing timing stays missing; different timing cohorts are
explicit. Run with python3; outputs stay beside this file.
"""
import csv
import hashlib
import json
import os
import re
import statistics
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/kv-translation-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
rows = []
sources = {}


def read(rel):
    path = ROOT / rel
    raw = path.read_bytes()
    sources[rel] = hashlib.sha256(raw).hexdigest()
    return raw.decode()


def add(experiment, benchmark, pair, arm, metric, quality, n, source,
        ttft=None, first_logit=None, decode=None, total=None,
        scope="", notes="", context="", correct=None):
    assert 0 <= quality <= (5 if metric == "judge_mean_1_to_5" else 100)
    for v in (ttft, first_logit, decode, total):
        assert v is None or v > 0
    rows.append(dict(experiment=experiment, benchmark=benchmark,
                     source_to_receiver=pair, arm=arm, quality_metric=metric,
                     quality=quality, correct=correct, quality_n=n,
                     context_tokens=context, median_ttft_ms=ttft,
                     median_first_logit_ms=first_logit, decode_tokens_per_second=decode,
                     median_total_ms=total, timing_scope=scope, notes=notes,
                     source=str(ROOT / source)))


# Same 512 quality rows, NOT the separate exploratory 8K latency probe.
studio_src = "results/onetriangle-qwen-studio-20261003/benchmark-v4/benchmark-rows.jsonl"
studio = [json.loads(s) for s in read(studio_src).splitlines()]
quality = [r for r in studio if r.get("experiment") == "quality"]
case_sets = []
for arm in ("source_native", "target_native", "mapped"):
    part = [r for r in quality if r["arm"] == arm]
    assert len(part) == 512
    ids = {(r["document_id"], r["question_index"]) for r in part}
    assert len(ids) == 512
    case_sets.append(ids)
    assert all(r["decode"]["finish_reason"] == "eos" for r in part)
    correct = sum(r["correct"] for r in part)
    add("qwen_studio_v4", "Synthetic operational-document QA", "Qwen3 8B → Qwen3 32B",
        arm, "exact_answer_plus_eos_percent", correct / 512 * 100, 512, studio_src,
        ttft=statistics.median(r["full_first_token_ms"] for r in part),
        scope="Same 512 quality questions (128 documents × 4); median full first-token time",
        notes="Task-trained translator; zero mapped target-prefix forwards; excludes model load/HTTP; not general-language validation",
        context=f'{min(r["context_tokens"] for r in part)}–{max(r["context_tokens"] for r in part)}', correct=correct)
assert case_sets[0] == case_sets[1] == case_sets[2]

qasper_src = "results/onetriangle-qwen-generalization-20261004/qasper-report.json"
qasper = json.loads(read(qasper_src))
for arm, m in qasper["metrics"].items():
    assert m["questions"] == 32 and m["truncated"] == 0
    add("qasper_v4", "QASPER validation", "Qwen3 8B → Qwen3 32B", arm,
        "answer_f1_points", 100 * m["answer_f1"], 32, qasper_src,
        ttft=m["median_full_first_token_ms"], total=m["median_full_answer_ms"],
        scope="Same 32 questions; summed measured stages; descriptive shared-host sequential timing",
        notes="Quality regressed; native headroom gate failed. Source report permits no comparative speed claim; excludes HTTP/load/scheduling",
        context="1198–9040")

audio_src = "results/ultravox-70b-to-8b-audio-20260830/co_resident_summary.json"
audio = json.loads(read(audio_src))
for arm, m in audio["arms"].items():
    add("ultravox70_openbookqa", "VoiceBench OpenBookQA", "Ultravox 70B NF4 → Ultravox 8B BF16", arm,
        "accuracy_percent", m["accuracy"] * 100, m["count"], audio_src,
        ttft=m["median_ttft_seconds"] * 1000, decode=m["median_decode_tps"],
        total=m["median_audio_plus_128_tokens_seconds"] * 1000,
        scope="Quality n=71 (indices384–454); SEPARATE timing n=1 (sample386), 5 repeats after warmup, forced128 tokens",
        notes="Historical holdout subsequently reused; model loading excluded; serialized arm is historical reference",
        correct=m["correct"])

mixed_src = "results/ultravox-8b-to-1b-audio-20260830/HIGH_TPS_CAMPAIGN_20260903.md"
mixed_text = read(mixed_src)
assert "133.0 tok/s natural" in mixed_text and "136.3 tok/s" in mixed_text
for experiment, benchmark, n, scores, tps, note in [
    ("original_r32_obqa", "VoiceBench OpenBookQA",71,{"native_1b":26,"mapped_only":19,"mapped_residual":36,"native_8b":49},134.9,"Original OpenBookQA-only rank32 residual; 144.4 tok/s forced128; native ~145/~64 TPS are approximate references, not matched cohort timings"),
    ("original_r32_mmsu", "VoiceBench MMSU",64,{"native_1b":19,"mapped_residual":16,"native_8b_nf4":32},None,"Prospective confirmation FAILED; OpenBookQA-only residual; source NF4 versus BF16 training captures"),
    ("mixed_r16_mmsu", "VoiceBench MMSU", 64, {"native_1b":11,"mapped_only":13,"mapped_residual":20,"native_8b":34},133.0,"Fresh sealed64; mixed-r16; timing reported in campaign Markdown, raw timing not locally recomputed"),
    ("mixed_r16_obqa", "VoiceBench OpenBookQA",71,{"native_1b":26,"mapped_residual":27},141.8,"Reused original holdout; mixed-r16; 150.0 tok/s on a separate forced128 measurement"),
    ("convmap_r64_mmsu", "VoiceBench MMSU",64,{"native_1b":11,"mapped_residual":24,"native_8b":28},None,"Fresh sealed64; DIFFERENT convmap-r64 checkpoint; no MMSU-specific timing found"),
    ("convmap_r64_obqa", "VoiceBench OpenBookQA",71,{"native_1b":26,"mapped_residual":34},None,"Reused original holdout; convmap-r64; no associated timing found"),
]:
    for arm, correct in scores.items():
        add(experiment,benchmark,"Ultravox 8B → Ultravox 1B",arm,"accuracy_percent",correct/n*100,n,mixed_src,
            decode=tps if arm=="mapped_residual" else None,
            scope="Transfer natural decode speed only; no matched native timing/TTFT reported" if tps else "No same-benchmark latency found",
            notes=note,correct=correct)
for experiment,n,scores,tps in [
    ("mixed_r16_alpaca",48,{"native_1b":3.94,"mapped_residual":2.60,"native_8b":4.44},137.4),
    ("convmap_r64_alpaca",28,{"native_1b":4.11,"mapped_residual":4.11,"native_8b":4.57},136.3),
]:
    for arm, score in scores.items():
        add(experiment,"VoiceBench spoken AlpacaEval","Ultravox 8B → Ultravox 1B",arm,"judge_mean_1_to_5",score,n,mixed_src,
            decode=tps if arm=="mapped_residual" else None,scope="Natural transfer decode speed from same reported free-form run; no TTFT/native speed",
            notes="Blind local70B judge rubric; judge score is NOT accuracy; different checkpoint and cohort per experiment")

prospective_src = "results/ultravox-audio-optimization-20260831/FINAL_RESULTS.md"
read(prospective_src)
for benchmark,counts in [("VoiceBench MMSU",[40,36,39]),("VoiceBench BBH",[24,30,41]),("VoiceBench IFEval",[10,40,44])]:
    for arm,correct in zip(["mapped","native_8b","native_70b"],counts):
        add("ultravox70_prospective",benchmark,"Ultravox 70B → Ultravox 8B",arm,"accuracy_percent",correct/64*100,64,prospective_src,
            scope="No completed same-run latency found",notes="Prospective192 total; overall promotion FAILED; historical OpenBookQA timing must not be assigned here",correct=correct)

# Parse report lines to preserve native differences, including 72B 63/64 at1K/2K.
for size,rel in [
    ("14B","results/cross-family-sparse-20261002/RESULTS.md"),
    ("32B","results/cross-family-sparse-scale32-20261002/RESULTS.md")]:
    content=read(rel)
    pattern=r"\*\*([\d,]+) tokens:\*\* native ([\d.]+) ms; dense ([\d.]+) ms; sparse ([\d.]+) ms\..*?Quality: native (\d+)/64; dense (\d+)/64; sparse (\d+)/64"
    matches=re.findall(pattern,content,re.S)
    assert len(matches)==4
    for token,nat,dense,sparse,nc,dc,sc in matches:
        for arm,latency,correct in [("target_native",nat,nc),("dense",dense,dc),("sparse",sparse,sc)]:
            add("llama_qwen"+size,"Synthetic box-color recall","Llama3.1 8B → Qwen3 "+size,arm,"exact_answer_plus_eos_percent",int(correct)/64*100,64,rel,
                first_logit=float(latency),scope="Same64 fact sets reused across lengths; 3 paired repeats per case",
                notes="Task-trained; frozen overall quality gate "+("PASSED" if size=="14B" else "FAILED at2K/4K"),context=int(token.replace(",","")),correct=int(correct))

scale72_src="results/cross-family-scale72-20261003/RESULTS.md"
read(scale72_src)
for tokens,nc,sc,nat,translated in [(1024,63,63,252.30,129.43),(2048,63,64,513.22,178.72),(4096,64,61,1039.21,285.80),(8192,64,60,2180.14,517.23)]:
    for arm,c,ms in [("target_native",nc,nat),("sparse",sc,translated)]:
        add("llama_qwen72_development","Synthetic box-color recall","Llama3.1 8B → Qwen2.5 72B",arm,"recorded_exact_answer_percent",c/64*100,64,scale72_src,
            first_logit=ms,scope="Adaptive development; 64 dependent questions from8 shared fact sets per length; 3 repeats",
            notes="Rejected candidate; final set unused; native3 H100s vs transfer4; recorded EOS omits terminal token IDs",context=tokens,correct=c)

early_src="results/kv-transfer/qwen3-32b-to-8b-three-arm-20260825T212500Z/three-arm-summary.md"
read(early_src)
for task,native,mapped in [("HellaSwag",72.6,62.1),("PIQA",78.3,76.3)]:
    for arm,value in [("native_8b",native),("mapped",mapped)]:
        add("qwen32_to8_tasks",task,"Qwen3 32B → Qwen3 8B",arm,"accuracy_percent",value,None,early_src,
            scope="No matched task timing; separate systems sweep is recorded separately",notes="Quality transfer rejected; quality n not stated in summary")
for arm,c,ttft,tps,total in [("native_8b",100,173.17,47.93,1486.96),("mapped",0,640.72,47.58,1964.70),("native_32b",100,577.20,27.31,2884.38)]:
    add("qwen32_to8_systems_4k","Real-corpus needle-retrieval systems prompt","Qwen3 32B → Qwen3 8B",arm,"needle_success_percent",c,1,early_src,
        ttft=ttft,decode=tps,total=total,scope="ONE retrieval prompt, 3 repeats after warmup, fixed64 generated tokens",
        context=4095,notes="Not HellaSwag/PIQA timing; tiny systems diagnostic")

with (HERE/"kv-translation-inventory.csv").open("w") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(HERE/"kv-translation-inventory.json").write_text(json.dumps({"rows":rows,"source_sha256":sources},indent=2)+"\n")

plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","axes.labelsize":11})
fig,axs=plt.subplots(2,2,figsize=(14,10))
fig.subplots_adjust(left=.075,right=.975,bottom=.20,top=.86,wspace=.25,hspace=.85)
fig.suptitle("Actual cross-model KV translation: quality and measured latency",fontsize=19,x=.075,ha="left",y=.97)
fig.text(.075,.927,"Each panel is a separate experiment. Purple diamonds = translated cache; every point names the models.",fontsize=11)
fig.text(.075,.9,"Lower latency and higher quality are preferable within a panel. Timing protocols differ across panels.",fontsize=11)
PURPLE="#7a4fa0";DARK="#353535";GRAY="#657078"

def panel(ax,title,subset,xfield,xlabel,ylabel,labels,offsets,caption,xlim,ylim):
    ax.set_title(title,loc="left",fontsize=13,pad=13)
    for r,label,offset in zip(subset,labels,offsets):
        mapped=r["arm"] in {"mapped","sparse","co_resident_nf4_transfer"}
        color=PURPLE if mapped else (GRAY if "8B" in label or "source" in label else DARK)
        x=r[xfield];y=r["quality"]
        ax.scatter(x,y,s=95,c=color,marker="D" if mapped else "s",zorder=3)
        unit="s" if xfield=="plot_total_s" else "ms"
        value=f"{x:,.2f}" if unit=="s" else f"{x:,.1f}"
        txt=f"{label}\n{y:.1f} · {value} {unit}"
        ax.annotate(txt,(x,y),xytext=offset,textcoords="offset points",fontsize=10,
                    ha="right" if offset[0]<0 else "left",va="bottom" if offset[1]>=0 else "top",color=color)
    ax.set(xlabel=xlabel,ylabel=ylabel,xlim=xlim,ylim=ylim)
    if "%" in ylabel:
        ax.set_yticks([v for v in ax.get_yticks() if ylim[0] <= v <= 100])
    ax.grid(axis="both",alpha=.18)
    ax.text(0,-.27,caption,transform=ax.transAxes,fontsize=10,ha="left",va="top",linespacing=1.35)

public=[r for r in rows if r["experiment"]=="ultravox70_openbookqa" and r["arm"]!="serialized_transfer"]
public.sort(key=lambda r:{"native_8b":0,"co_resident_nf4_transfer":1,"native_70b":2}[r["arm"]])
for r in public:r["plot_total_s"]=r["median_total_ms"]/1000
panel(axs[0,0],"A  Public · VoiceBench OpenBookQA",public,"plot_total_s","Audio + 128 generated tokens (seconds)","Accuracy (%)",
      ["Native Ultravox 8B","Ultravox 70B → 8B","Native Ultravox 70B"],[(12,-15),(12,10),(-12,10)],
      "Quality: 71 questions. Timing: ONE separate sample, 5 repeats.\nHistorical NF4 source run; excludes model loading.",(1.3,10),(59,104))
q=[r for r in rows if r["experiment"]=="qasper_v4"]
panel(axs[0,1],"B  Public · QASPER",q,"median_ttft_ms","Median measured first-token time (ms)","Answer F1 (0–100)",
      ["Native Qwen3 8B","Native Qwen3 32B","Qwen3 8B → Qwen3 32B"],[(10,12),(-12,12),(12,-12)],
      "Same 32 questions, 1.2K–9.0K context. Quality regressed.\nShared-host stage timings: descriptive; no speedup claim.",(100,670),(12,57))
s=[r for r in rows if r["experiment"]=="qwen_studio_v4"]
panel(axs[1,0],"C  Synthetic · Operational-document QA",s,"median_ttft_ms","Median full first-token time (ms)","Exact answer + EOS (%)",
      ["Native Qwen3 8B","Native Qwen3 32B","Qwen3 8B → Qwen3 32B"],[(10,-12),(-12,-14),(12,12)],
      "Same 512 questions from 128 documents; 636–2,306 tokens.\nTask-trained V4; timings are for these quality rows.",(65,285),(76,106))
s=[r for r in rows if r["experiment"]=="llama_qwen32B" and r["context_tokens"]==8192 and r["arm"]!="dense"]
panel(axs[1,1],"D  Synthetic · Box-color recall at 8K",s,"median_first_logit_ms","Median full first-logit time (ms)","Exact answer + EOS (%)",
      ["Native Qwen3 32B","Llama3.1 8B → Qwen3 32B"],[(-12,12),(12,-13)],
      "Same 64 fact sets; 3 repeats. Sparse token alignment.\n8K: 61/64 vs 64/64. Overall frozen gate failed at 2K/4K.",(350,1370),(90,106))
fig.text(.075,.023,"Source: local kv_cache result artifacts; Aug 30–Oct 4 campaign folders. Inventory also includes MMSU decode speed and failed runs.\nNo hosted-request latency or equal-total-GPU throughput claim. Exact source paths and timing scopes are in the accompanying CSV/JSON.",fontsize=10,linespacing=1.4)
for extension in ("png","pdf","svg"):
    fig.savefig(HERE/f"kv-translation-quality-latency.{extension}",dpi=190,facecolor="white")
print(json.dumps({"inventory_rows":len(rows),"sources":len(sources),"figure":str(HERE/"kv-translation-quality-latency.png"),
                  "studio_same_rows":[{k:r[k] for k in ("arm","quality","quality_n","median_ttft_ms","context_tokens")} for r in rows if r["experiment"]=="qwen_studio_v4"]},indent=2))
