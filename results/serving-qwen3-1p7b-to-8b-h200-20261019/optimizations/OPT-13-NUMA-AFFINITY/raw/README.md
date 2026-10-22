# OPT-13 raw evidence

- `numa1-chat-200.json`: canonical paired chat run. `baseline` is unpinned
  production and `candidate` is NUMA-pinned with `taskset`; 200/200 exact.
- `numa1-simple-200.json`: independent simple-prompt run. Despite the script
  labels, `threads1` on port 8000 is unpinned production and `default` on port
  8004 is NUMA-pinned; 200/200 exact.

Both files were copied from `/opt/` on the H200 without modification.
