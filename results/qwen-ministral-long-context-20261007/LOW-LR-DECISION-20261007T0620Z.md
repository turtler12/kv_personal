# Smaller learning rates after the position-coverage comparison

Both position-coverage candidates finished256new updates from joint480, reaching
736updates. All training objectives and gradients were finite. Both used identical
cases and reset schedules. LR3e-5 had higher behavioral loss, raw-cache loss and
larger gradient spikes than LR1e-5. This supports a comparison under this protocol;
it does not establish a general optimal learning rate.

On the SAME16development cases at each length, with case hashes checked against
the joint480 evaluation, LR1e-5 scored13/16 at2K,10/16 at16K,7/16 at32K.
LR3e-5 scored11/16,6/16,4/16. Parent joint480 scored12/16,8/16,8/16.
All mapped evaluations avoided receiver context prefill. Native scores remain
12/16,14/16,12/16; prose-format failures remain strict failures. No final cases
were used. These small-sample differences are development guidance, not proof of
general improvement or degradation.

Use joint480 as the shared parent for the next test because its weaker long
length is8/16, versus7/16 and4/16 for the new candidates. Preserve all candidates.
Parent checkpoint is runs/joint-vs-residual-v003-20261007T0505/segment5/joint/
step-00064.pt, SHA2564f137a80c474dc411d902b360cfe30bee5fa0f9a7cec02423d0049aba485b4b3.

Next compare JOINT learning rates3e-6 and1e-6 on512fresh synthetic training
cases. The smaller rates test whether slower updates retain learned behavior
while absorbing coverage across positions. Both language models remain frozen.
Cases were CPU validated before any model outcomes; see
next512-input-preflight-0617.jsonl for512distinct hashes and every rejected block.
Each long budget gets64new cases,16per first-fact stratum. Task counts are
approximately balanced. This increases data as well as reducing learning rate;
between-run LR comparisons hold cases and resets constant.

Nine contiguous ranges use existing v003 CLI:
- start6000,8updates;
- start6024,40updates;
- start6072,80updates;
- start7001,64updates;
- start7073,8updates;
- start7089,56updates;
- start8002,56updates;
- start8066,72updates;
- start9003,128updates.

Six8-case blocks are omitted ONLY for malformed counterfactual/token budgets,
before model outcomes. Pass the fixed last checkpoint between segments; AdamW
restarts because v003 lacks optimizer-state persistence. Total planned lineage
is992updates, not1248: the736candidate is NOT the parent. Use chunk512,
seed20261007,dev_cases1,evaluate_every32. Probes are telemetry only.

After all segments, compare both fixed last checkpoints on the same16development
cases per budget before making another decision. Final64-case quality, native
format/reconstruction, source/causal controls, natural-document QA and warm/cold
systems gates are unchanged. Do not promote on single probes or training loss.

Use GPU0/1 forLR3e-6 andGPU2/3 forLR1e-6, under the own and shared existing locks.
Check completion and occupancy before launch; never duplicate a live job.
This uses already-deployed v003 only. The v004 seven-file export remains blocked
pending explicit user approval; no remote patch or new-source upload is allowed.
