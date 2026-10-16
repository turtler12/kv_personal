#!/bin/bash
# A DevEval harness copy on /dev/shm (noexec): cp -a of /root/deveval, every shared object symlinked to the original's.
# Validate a new copy against the original's scores before scoring with it (scratchpads/1015_ft_state.md).
for c in "$@"; do
  D=/dev/shm/deveval_$c
  [ -d $D ] || cp -a /root/deveval $D
  n=0
  while IFS= read -r -d '' f; do
    rel=${f#$D/}
    [ -f "/root/deveval/$rel" ] && { ln -sf "/root/deveval/$rel" "$f"; n=$((n+1)); }
  done < <(find $D/Source_Code -type f \( -name "*.so" -o -name "*.so.*" \) -print0)
  echo "$c: $n shared objects linked"
done
