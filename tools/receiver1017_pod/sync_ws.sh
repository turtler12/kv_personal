#!/usr/bin/env bash
# ONE serialized writer: local results -> /workspace (whole-file copies, geesefs-safe flags). flock: never two at once.
# usage: sync_ws.sh [answers <M>]   (no args = results + mappers + runconfigs + queue/logs)
exec 9>/root/rs/q/sync.lock; flock 9
D=/workspace/lambda_OT/kvt/receiver1017
RS="rsync -rl --no-perms --no-owner --no-group --omit-dir-times --inplace"
timeout 10 stat /workspace/lambda_OT >/dev/null || { echo "workspace probe FAILED"; exit 1; }
if [ "${1:-}" = answers ]; then
  M=$2; S=/root/rs/answers/$M/cap1024
  [ -f $S/manifest.json ] || { echo "no $S/manifest.json"; exit 1; }
  mkdir -p /workspace/lambda_OT/kvt/policy_answers/$M/cap1024
  timeout 1800 $RS $S/ /workspace/lambda_OT/kvt/policy_answers/$M/cap1024/ && echo "answers $M synced"
  exit 0
fi
mkdir -p $D
for sub in reason cache mappers runconfigs; do timeout 3600 $RS --exclude '_resume/' --exclude 'native/1.7B/' --exclude 'native/8B/' /root/rs/$sub/ $D/$sub/ || echo "WARN $sub"; done
mkdir -p $D/q_logs; timeout 600 $RS /root/rs/q/ /root/rs/logs $D/q_logs/ || true
date -u +%FT%TZ > /root/rs/q/SYNCED_AT; cp /root/rs/q/SYNCED_AT $D/SYNCED_AT
echo "synced -> $D"
