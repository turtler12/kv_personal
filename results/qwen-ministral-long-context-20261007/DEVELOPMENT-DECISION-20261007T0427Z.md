# 256-update development comparison — 2026-10-07 04:27 UTC

The64-update approved-code trials completedexit0 withfinitegradients. Affine:
last8meanloss1.7492, cacheMSE0.4267, allthreeone-caseprobesincorrect. Residual:
last8meanloss0.5871, cacheMSE0.2583, 2Kprobecorrectbut16K/32Kexactincorrect.
The16Kresidual outputcontains correctvalueprefix followedbywrongcharacters;
32Kalsohaswrongcharacters. No partial-credit change toacceptance ismade.

Next development-only comparison from ORIGINALridge, seed20261007:
- affineGPU0/1:256steps,learning_rate1e-5 (reduced10x becausecacheerrorgrew),
- residualGPU2/3:256steps,learning_rate1e-4.
Bothusechunk_size512,dev_cases1,evaluate_every128. Low-countprobesareonlytraining
telemetry: theycannotselect/promoteafinalmodelorreplacefullgates. Lossdifferences
aloneare nottaskquality. Preserveallcheckpoints andcompareafterrun; nofinaldata.
Remote: runs/training-development256-v003-20261007T0427.
No newcodeexport orremotepatch. Existing own/sharedlocksandGPU0–3only.
Thefullnativeformatgate,synthetic64-casegates,causalcontrols,naturalbenchmark,
andwarm/coldlatencyevidence remainrequired. Newsourceuploadapproval ispending.
