from __future__ import annotations
import json, os, platform, time
from pathlib import Path
import torch
from router.research.real_kv_transfer.config import load_config
from router.research.real_kv_transfer.latency import benchmark_transfer_phases, synchronized_benchmark
from router.research.real_kv_transfer.mapper import load_mapper_artifact
from router.research.real_kv_transfer.modeling import QwenRotaryAdapter, load_pinned_checkpoint
from router.research.real_kv_transfer.cache_adapter import create_dynamic_cache
from router.research.real_kv_transfer.residual_rollout import (SameLayerLowRankKVResidual, _apply_residual_to_base, _base_cache, _load_final_wikitext_samples, _model_pin)
from router.research.real_kv_transfer.diagnostic_execution import load_diagnostic_validation_chunks
CONFIG=Path('/home/ubuntu/kv_cache_ridge_residual_359ff91/configs/kv-transfer/qwen3-4b-instruct-2507-to-thinking-2507.yaml')
MAPPER=Path('/home/ubuntu/kv-runs/sibling-20260815T053200Z/instruct-to-thinking/fit/mapper-k8.safetensors')
CHECKPOINT=Path('/home/ubuntu/kv-runs/ridge-residual-20260816T000745Z/rank8-lr3e-4/checkpoint-step-00080.pt')
OUT=Path(os.environ['BENCH_OUT']); SOURCE_DEVICE=os.environ.get('SOURCE_DEVICE','cuda:0'); TARGET_DEVICE=os.environ.get('TARGET_DEVICE','cuda:1'); WARMUPS=5; REPS=15
def sync(): torch.cuda.synchronize(TARGET_DEVICE)
def mk_residual(payload=None):
    r=SameLayerLowRankKVResidual(torch=torch,layers=36,heads=8,head_dim=128,rank=8,kind='linear')
    if payload is not None: r.load_state_dict(payload['model'])
    return r.to(device=TARGET_DEVICE,dtype=torch.float32)
def main():
    started=time.time(); OUT.mkdir(parents=True,exist_ok=False); cfg=load_config(CONFIG)
    source=load_pinned_checkpoint(_model_pin(cfg.source),torch_dtype='bfloat16',device_map={'':SOURCE_DEVICE},local_files_only=True)
    target=load_pinned_checkpoint(_model_pin(cfg.target),torch_dtype='bfloat16',device_map={'':TARGET_DEVICE},local_files_only=True)
    source.model.eval().requires_grad_(False); target.model.eval().requires_grad_(False)
    artifact=load_mapper_artifact(MAPPER,device=TARGET_DEVICE,dtype=torch.bfloat16)
    source_rope=QwenRotaryAdapter(source.model); target_rope=QwenRotaryAdapter(target.model)
    pin=cfg.data.wikitext
    chunk=load_diagnostic_validation_chunks(tokenizer=target.tokenizer,dataset_id=pin.dataset_id,name=pin.name,split=pin.split,revision=pin.revision,text_key=pin.text_key,chunk_length=8192,count=1,chunk_offset=25)[0]
    sample_id=chunk.exact_id; ids=torch.tensor([chunk.tokens],dtype=torch.long)
    prefix=ids[:,:-1]; boundary=ids[:,-1:].to(TARGET_DEVICE)
    with torch.inference_mode():
        src=source.model(input_ids=prefix.to(SOURCE_DEVICE),use_cache=True); source_cache=src.past_key_values
    positions=torch.arange(prefix.shape[1],device=TARGET_DEVICE); payload=torch.load(CHECKPOINT,map_location='cpu'); residual=mk_residual(payload); sync()
    def ridge():
        with torch.inference_mode(): return _base_cache(source_cache,artifact,positions=positions,source_rope=source_rope,target_rope=target_rope,base_mode='ridge')
    base=ridge(); sync()
    def residual_only():
        with torch.inference_mode(): return _apply_residual_to_base(base,residual,positions=positions,base_mode='ridge',source_rope=source_rope,target_rope=target_rope)
    def combined():
        with torch.inference_mode():
            b=ridge(); return _apply_residual_to_base(b,residual,positions=positions,base_mode='ridge',source_rope=source_rope,target_rope=target_rope)
    def boundary_decode(cache):
        dynamic=create_dynamic_cache(tuple((layer.keys,layer.values) for layer in cache)); cp=torch.tensor([prefix.shape[1]],device=TARGET_DEVICE,dtype=torch.long)
        with torch.inference_mode(): return target.model(input_ids=boundary,past_key_values=dynamic,cache_position=cp,position_ids=cp.unsqueeze(0),use_cache=True)
    def baseline_prefill():
        with torch.inference_mode(): return target.model(input_ids=ids.to(TARGET_DEVICE),use_cache=True)
    corrected=residual_only(); sync(); assert len(corrected)==36 and corrected[0].keys.shape==(1,8,prefix.shape[1],128)
    out=boundary_decode(corrected); sync(); assert tuple(out.logits.shape[:2])==(1,1) and torch.isfinite(out.logits).all()
    torch.cuda.reset_peak_memory_stats(TARGET_DEVICE)
    residual_summary=synchronized_benchmark(residual_only,phase='residual_only',warmups=WARMUPS,repetitions=REPS,synchronize=sync)
    ridge_summary=synchronized_benchmark(ridge,phase='ridge_only',warmups=WARMUPS,repetitions=REPS,synchronize=sync)
    combined_summary=synchronized_benchmark(combined,phase='ridge_plus_residual',warmups=WARMUPS,repetitions=REPS,synchronize=sync)
    ridge_pipeline=benchmark_transfer_phases(mapper=ridge,boundary=boundary_decode,baseline_prefill=baseline_prefill,prefix_length=ids.shape[1],warmups=3,repetitions=10,synchronize=sync,metadata={'variant':'ridge','hardware_deviation':'H100; declared product gates target L40S'})
    corrected_pipeline=benchmark_transfer_phases(mapper=combined,boundary=boundary_decode,baseline_prefill=baseline_prefill,prefix_length=ids.shape[1],warmups=3,repetitions=10,synchronize=sync,metadata={'variant':'ridge_plus_residual','hardware_deviation':'H100; declared product gates target L40S'})
    peak=torch.cuda.max_memory_allocated(TARGET_DEVICE)
    def construct_and_state_transfer(): return mk_residual(payload).key_a
    construct_summary=synchronized_benchmark(construct_and_state_transfer,phase='construct_state_to_h100',warmups=3,repetitions=10,synchronize=sync)
    result={'schema':'kv-transfer-posthoc-residual-latency-8k/v1','historical_run_modified':False,'timestamp_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'elapsed_seconds_including_model_load':time.time()-started,'hardware':{'device':torch.cuda.get_device_name(torch.device(TARGET_DEVICE).index or 0),'source_device':SOURCE_DEVICE,'target_device':TARGET_DEVICE,'torch':torch.__version__,'cuda':torch.version.cuda,'hostname':platform.node()},'inputs':{'config':str(CONFIG),'mapper':str(MAPPER),'checkpoint':str(CHECKPOINT),'sample_id':sample_id,'prefix_tokens':ids.shape[1],'mapped_cache_tokens':prefix.shape[1],'boundary_tokens':1,'dtype_models':'bfloat16','dtype_residual':'float32','warmups':WARMUPS,'repetitions':REPS},'functional_check':{'layers':len(corrected),'layer0_key_shape':list(corrected[0].keys.shape),'boundary_logits_shape':list(out.logits.shape),'finite_logits':True,'oracle_baseline':'full target-model prefill callable'},'residual_only':residual_summary.to_dict(include_samples=True),'ridge_only':ridge_summary.to_dict(include_samples=True),'ridge_plus_residual':combined_summary.to_dict(include_samples=True),'constructor_and_checkpoint_state_to_h100':construct_summary.to_dict(include_samples=True),'ridge_pipeline':ridge_pipeline.to_dict(include_samples=True),'ridge_plus_residual_pipeline':corrected_pipeline.to_dict(include_samples=True),'target_peak_memory_allocated_bytes':peak,'notes':['Post-hoc benchmark, not historical instrumentation.','Residual-only includes exact production FP32 matmuls, RoPE strip/apply, BF16 casts, additions, and output cache allocation on a real 8191-token WikiText cache.','Source prefill is excluded from transfer timing by public benchmark API.','Baseline is full target-model prefill, never target-cache reinjection.','H100 timing is a hardware deviation from declared L40S product gates.']}
    (OUT/'latency.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'out':str(OUT),'residual_p50_ms':residual_summary.p50_ms,'residual_p95_ms':residual_summary.p95_ms,'ridge_p50_ms':ridge_summary.p50_ms,'combined_p50_ms':combined_summary.p50_ms,'ridge_transfer_p50_ms':ridge_pipeline.transfer.p50_ms,'corrected_transfer_p50_ms':corrected_pipeline.transfer.p50_ms,'target_prefill_p50_ms':corrected_pipeline.baseline_prefill.p50_ms,'prefix_tokens':ids.shape[1]},sort_keys=True))
if __name__=='__main__': main()
