# Mapper drift diagnostic: independently validated

The original-host CPU analysis completed successfully. Root and an independent
read-only reviewer checked artifact, script, source, configuration and all six
checkpoint bindings. V6/V7 step0 states are bit-identical; layer selection and
normalization buffers remain fixed during training. All reported numeric fields
are finite. Private tensor payloads remain on the original GPU host.

At selected step384, affine parameter L2 drift is 2.681 in V6 versus 1.919 in V7;
residual drift is 0.352 versus 0.237. Raw weight relative drift falls from 0.763%
to 0.547% with the lower learning rate. All 80 layers change. The affine block
accounts for about 98% of squared parameter drift, but also contains about 96%
of trainable parameters: this proportion alone does not establish its influence
on outputs.

Folded BF16 parameter rounding is approximately 0.16% relative L2. These are
parameter-space errors, not cache, logit or answer errors. Lower learning rate
reduces drift without consistently resolving development failures. The evidence
supports finishing the fixed-checkpoint precision diagnostic; freezing the
ridge affine while training the residual remains an untested possible next
experiment. No causal or quality-success claim follows from this analysis.

Full hashes and recomputed values are recorded in
`remote-evidence/mapper-drift-diagnostic-v1-independent-validation.json`.
