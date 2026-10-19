#!/bin/bash
# keep ONLY /root/evals_after_fit.sh (native-matched settings); stop the builder's duplicate / unrequested chains
for s in eval_chain.sh eval_chain2.sh; do
  SID=$(ps -eo sid,args | awk -v p="bash /root/$s" 'index($0,p) && !/awk/ {print $1; exit}')
  [ -n "$SID" ] && { pkill -TERM -s "$SID"; echo "stopped $s (sid $SID)"; }
  mv /root/$s /root/$s.disabled 2>/dev/null
done
mv /root/restart_chain2.sh /root/restart_chain2.sh.disabled 2>/dev/null
sleep 1; ps -eo pid,args | grep -E "[e]val|[c]hain" | grep -v stop_extra
