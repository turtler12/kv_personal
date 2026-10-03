# v2 memory repair before final evaluation

comparison-v1 failed during the first8K development preflight at1790990905.
The folded mapper expanded all64 target-layer features inFP32; torch.cat tried
allocating8.01GiB onGPU0, with6.66GiBfree. No final row or outcome was produced.
Failed source, output, config, log and exit are preserved. Frozen checkpoint,
original PLAN.md, final-cases.json and model placement remain unchanged.

New immutable source src-v2 / output comparison-v2 will bound temporary memory
by processing eight target layers per mapper/cache-construction group. Preserve
feature concatenation/order, foldedBF16 weights, sourcealignment, modeldtype,
all64 outputlayers and targetRoPE. Both dense andsparse arms use the same chunk
setting; their only mathematical difference remains alignment accumulation.
Default chunk setting0 retains existing14B implementation. No quantization,
length reduction, model movement, retraining or final-driven selection.

This directly fixes the observed8GiB mapper temporary. It also bounds the
adjacent known cache-construction peak: the58-layer GPU1 FP32 block would be
3.625GiB pluskeyrotation intermediates. Chunk8 makes that block0.5GiB at8K.
Full finalprediction andKVcache remain resident; this is temporary-buffer
bounding, not informationcompression or cachepruning. Record actualGPUpeak
and numerical/generatedtoken+EOS parity in the same8K development preflight.

Same64freshfacts×4lengths×3balancedrepetitions andall6controls. Samebeststep512,
source/targetrevisions, receiver first6layersGPU0 andremainingGPU1. NoCPU/disk
weightoffload. Samecoldmetadata/freshsourceprefill timingboundary. Report
chunked32B as such; do notattributeall gains relative to14B to modelsizealone.

Recheck source/input/repair-plan/failure hashes after BOTH sharedlocks andGPU
admission. Require priorv1FAILED andexit1, no successor/duplicate, preserveall
services. Test full/chunk parity andmemory-bounddispatch onCPU beforedeployment;
remoteCPUverify withoutCUDA, thenactual8KGPUpreflight precedesfinal. Keep every
failedattempt. Independentauditor must bindchunk8/config/32B placement and
v2deployment beforecertifying anyresult. Existingfollow-upremainsACTIVE.
