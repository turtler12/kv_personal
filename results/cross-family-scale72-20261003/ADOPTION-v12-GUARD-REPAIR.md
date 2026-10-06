# V12 preparation preserved; V13 repairs supervisor guards

V12's CPU adoption proof completed successfully and verified all nine inherited
checkpoints. No V12 GPU development or final evaluation ran. Its immutable
source and preparation outputs are preserved.

Final review found two supervisor admission gaps: final admission tested only
for the accepted-verdict file's presence, and a stale stage exit file could be
detected after launching a child. V13 uses a new source/output version and adds
explicit accepted=true, all-gates-pass, no-rejection, selected-checkpoint and
successful-development checks before final. It rejects stale stage logs/exit
receipts before any child launch.

The V13 scientific protocol, inherited V11 trajectory, frozen data, objective,
selection rule, model placement and evaluation gates are unchanged. Its adoption
template binds the preserved V12 preparation/proof receipts. No training or
checkpoint transfer occurs. V11 stays failed and unevaluated.
