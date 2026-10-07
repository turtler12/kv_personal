# Development-only 64-update comparison — 2026-10-07 04:21 UTC

The bounded8-update affine and residual diagnostics both completed allupdates,
including16Kand32Kbackwardpasses, withfinite loss/gradientnorms andexit0. Initial
andpost8 single-case development probes remainedincorrect. This supports running
an actual development-only comparison with existing approvedcode whileuploadis
blocked. It doesnotpass the failedfullnativeformatgate or establishtaskquality.

Run independent64-update affine and residual trials fromtheORIGINAL ridge,
notfromtheineligible8-update diagnosticcheckpoints. Use dev_cases1 only toavoid
the knownrepeatedinference memorygrowth, evaluate_every32, chunk_size512 and
seed20261007. Trainingdata remains theoriginaltrain namespace; nofinal used.
Compare trainingloss/finitegradients and preserve allcheckpoints. Theone-case
probe cannotselect orpromote a finalcandidate. A largercontext/causal/public
held-out evaluation after thecorrectednativegate remainsmandatorybeforepromotion.
Noacceptancecriterionorheld-outcount ischanged. Newprivatecodeexport remains
blocked. No newsource isexported by invoking existingremoteCLIparameters.

Remote attempt: runs/training-development-v003-20261007T0421.
PhysicalGPUs0/1 affine,2/3 residual, oneexistingown+sharedlocklease.
BothfrozenLMsremainunchanged. Preserve otherGPUjobs and everypriorattempt.
