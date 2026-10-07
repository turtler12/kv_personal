# Fresh development samples for fixed joint480

Freeze checkpoint SHA2564f137a80c474dc411d902b360cfe30bee5fa0f9a7cec02423d0049aba485b4b3
before seeing these outcomes. Use four deterministic additional DEV seeds,
starting sequentially at20261008, with four cases per2K/16K/32K budget. Each
fresh process invokes existing v003 train --steps0: no optimization or final data.
Four cases cover all three task types and four placement strata. Counts and
all strict native failures will be reported; no outcome-based sample filtering.

CPU-only input validation rejected seed20261008 because its2K lookup cases0/3
have counterfactual prefixes exceeding budget. All twelve inputs passed for
20261009,20261010,20261011. The next sequential seed20261012 is being validated
as a replacement before any model outcomes. Keep every validation failure.
This is an old generator defect; the local fix remains undeployed. The entire
invalid seed is rejected on token-fit validity, not model answer quality.

Run first pair seeds20261009/20261010 on GPUs0/1 and2/3, then the next pair after
successful completion and fourth-seed validation. Same checkpoint/mode/chunk512.
The original frequently viewed seed20261007 is reported separately. These fresh
16 cases/budget are still DEVELOPMENT, not the final64-case evaluation. Native
format, causal/source controls, natural documents and latency gates are unchanged.
Acquire both existing locks; only approved immutable v003 commands are used.
