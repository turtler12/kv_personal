# Bounded causal-control diagnostic for the fixed joint480 checkpoint

After the four-case-per-budget probe finishes, use the fixed last joint480
checkpoint from joint-vs-residual-v003-20261007T0505/segment5/joint/step-00064.pt
(SHA2564f137a80c474dc411d902b360cfe30bee5fa0f9a7cec02423d0049aba485b4b3).
Do not switch checkpoint based on individual control outcomes.

Run existing v003 evaluate --split dev --cases1 in separate fresh processes for
16K and32K. Each already-deployed evaluator runs native, split-native, mapped,
zero, wrong-source and no-context arms and three timed repeats after warmup.
Use seed20261007, chunk512, modejoint. One process/budget bounds the observed
memory accumulation: a16K full-control attempt previously consumed~52GB on its
first case;32K may approach the device limit. Preserve any OOM or partial data.
This is not validation of the local undeployed memory mitigation.

This diagnostic asks whether transferred information, rather than question-only
memorization, explains the now-correct development lookup. Wrong-source is
scored against its changed fact; zero/no-context retain the original answer.
It is only one case/budget, lacks the new source-model arm, and is NOT a final
quality/causality/latency pass. Report measured latency as preliminary only;
final timing still needs8cases per budget, repeats and successful task quality.
No final data used. All gates and the pending seven-script upload block remain.
Use GPUs0/1 for16K and2/3 for32K under both existing locks, with no source edits.
