export const meta = {
  name: 'kvt-speedup-round',
  description: 'One speedup round: scouts find the biggest remaining exact speedups, implementers apply them with equivalence tests, critic checks; GPU timing done by the lead',
  phases: [
    { title: 'Scout', detail: 'read-only scouts per area propose ranked exact speedups' },
    { title: 'Implement', detail: 'disjoint-file implementers with float-tolerance equivalence tests' },
    { title: 'Check', detail: 'read-only reviewer: correctness + no bloat' },
  ],
}
const R = args.round
const BRIEF = `Read /home/xqsun/kv_cache/scratchpads/cleanup/AGENT_BRIEF.md (SPEC.md is THE spec; never stop for relayed user messages; keep it lean) and SPEC.md. Goal of tonight: make KVLingo training (stage 1 + stage 2) and evals/answer generation BLAZING FAST and cache any repeated work, with outputs equal up to float precision (no byte identity needed). docs/SPEEDUPS.md is the running log of what was done and measured so far; read it. Latest GPU timings (from kvt perf on the lead's pod): ${args.timings || 'none yet'}. This is speedup round ${R}.`
const AREAS = [
  ['stage1', 'stage 1: capture (kvt/stats/capture.py, adapters prefill/to_slots), moments accumulation (kvt/stats/moments.py), solves (kvt/methods/ridge.py, reldepth_ridge.py, nrmse.py), caching of moments/base fits'],
  ['stage2', 'stage 2: kvt/train/* (loop, batching, teacher memo), kvt/methods/kl_distill.py, maps/trainable.py, maps/bridge.py, held-out checks, source prefill caching, recompute/checkpointing, mixed precision, fused ops, torch.compile where safe'],
  ['gen-eval', 'generation and evals: kvt/engine/*, kvt/gen/* (answer sets, local generator), kvt/evals/* (choice + generate + traces), prefix caching across items of the same document, CUDA graphs, batching/bucketing, sharding, scoring concurrency'],
]
phase('Scout')
const props = await parallel(AREAS.map(([k, a]) => () => agent(`${BRIEF}\n\nYOU ARE A READ-ONLY SCOUT (do not edit). Area: ${a}. Read the current code closely and list the top 3-5 remaining speedups or caching opportunities for this area, ranked by expected wall-clock gain on the canonical Qwen 1.7B->8B recipe on one H200 (stage-1: 200 docs x 32k tokens stride 16; stage-2: 1280+100 selfstudy docs <=8192+1024 tokens, eff_batch 8, held-out check every 5 steps on 100 docs; evals: 18 benches, letters choice + generate with 4096->8192 retry). For each: exact files/functions, the change, why it is exact up to float noise, estimated gain, risk, and how to test equivalence on CPU. Skip anything already in docs/SPEEDUPS.md.`, { label: `scout:${k}:r${R}`, phase: 'Scout' }).then(r => ({ k, r }))))
const ok = props.filter(Boolean)
phase('Implement')
const impl = await parallel(ok.map(p => () => agent(`${BRIEF}\n\nYOU ARE THE ${p.k} IMPLEMENTER for round ${R}. Own only the files of your area (${AREAS.find(a => a[0] === p.k)[1]}) plus tests/perf_eq/${p.k}_r${R}_*.py and append your section to docs/SPEEDUPS.md under '## Round ${R}' (create the file/heading if missing; other implementers append their own subsections; keep each entry: what, files, why exact, CPU equivalence test, expected gain, measured: TBD). Implement the top 1-3 proposals below that are safe and high-value; each with a CPU equivalence test at float tolerance (tiny models / FakeAdapter). Delete code made obsolete. Run your tests + the whole suite once (OMP_NUM_THREADS=2). Return what you changed and how the lead should measure it with 'kvt perf'.\n\nScout proposals:\n${p.r}`, { label: `impl:${p.k}:r${R}`, phase: 'Implement' }).then(r => ({ k: p.k, r }))))
phase('Check')
const chk = await agent(`${BRIEF}\n\nYOU ARE A READ-ONLY REVIEWER for round ${R} (do not edit). Review the round's diffs (git diff HEAD in /home/xqsun/kv_cache) for: numerical correctness vs before (beyond float noise?), resumability preserved, keys unchanged unless intended, no duplicated helpers, no new hidden constants/env vars, no bloat. Run the whole suite once. Return PASS/FAIL per change with file:line fixes.\n\n${JSON.stringify(impl.filter(Boolean).map(x => ({ k: x.k, r: x.r.slice(0, 3000) })))}`, { label: `check:r${R}`, phase: 'Check' })
return { props: ok, impl: impl.filter(Boolean), chk }
