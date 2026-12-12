# Inkling scalar experiment recovery snapshot

This local snapshot contains the experiment scripts, fitted gains, input plans, raw answer records, scored summaries, replay measurements, verification records and report. The reproduction folder also preserves the executed runtime source, original ridge index, replay feature manifest, compact-grid capture manifest, compact parent weights, and model/tokenizer revisions.

The original ridge weights and large captured tensors remain on the Inkling host at ubuntu@68.209.106.122. Their expected hashes are recorded in reproduction/remote-dependencies.json. These external dependencies have not been verified in a private backup destination.

The authorized GitHub destination turtler12/kv_personal returned private=false and visibility=public during this backup attempt. R2 requests returned AccessDenied. This snapshot was retained locally and no experiment data was pushed to the public repository.

Keep the host and local experiment directory until private backup verification succeeds. The isolated local branch is experiment/inkling-scaling-20261211 in /Users/medha/Desktop/yc/kv_personal_scaling_backup.
