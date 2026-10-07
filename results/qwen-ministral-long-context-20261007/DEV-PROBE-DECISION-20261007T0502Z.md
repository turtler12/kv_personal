# Broader development probe after recovery

Once all three recovery segments exit0, evaluate each fixed last segment3
checkpoint through the existing v003 train --steps0 --dev-cases4 path. This
performs ZERO optimizer updates and evaluates native/mapped arms on four cases
at each of2K,16K,32K: two lookup cases (different placement strata), one
composition, one prose. Use the same seed20261007 and chunk512, fresh process
per candidate. Record all generated outputs and native failures. The known
prose-format contract defect is not re-scored as a pass.

This12-case-per-candidate probe is development evidence only, with only four
cases per long budget. It is not the final64-case test and lacks causal/source
controls, natural documents, and latency. None of the emitted best.pt/selection
files authorizes final promotion. The loaded checkpoint is fixed by training
segment completion, not chosen from single-case outcomes.

Why four cases: the earlier twelve-per-budget train0 probe accumulated target
memory and failed at32K. Based on that measured increment, four cases per budget
is a bounded diagnostic below the estimated device limit. This is a new bounded
probe, not a claim the memory leak is fixed. Preserve any partial failure.

Use only deployed v003 code and CLI options, GPUs0/1 affine and2/3 residual,
under both existing locks; no source export or remote patches. Required full
corrected evaluation remains pending explicit upload approval.
