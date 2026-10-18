#!/bin/bash
# write/read bytes of python processes whose args contain the substring $1
for p in $(ps -eo pid,args | awk '$2 ~ /python/ {print $1}'); do
  a=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null); case "$a" in *"$1"*) echo "$p ${a:0:90}"; grep -E "^(rchar|wchar|write_bytes)" /proc/$p/io;; esac
done 2>/dev/null
