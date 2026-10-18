#!/bin/bash
# kill the python process(es) whose args contain ALL given substrings: bash killjob.sh <substr>...
for p in $(ps -eo pid,args | awk '$2 ~ /python/ {print $1}'); do
  a=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null); ok=1
  for s in "$@"; do case "$a" in *"$s"*) ;; *) ok=0;; esac; done
  [ $ok = 1 ] && { echo "kill $p: ${a:0:160}"; kill $p; }
done
