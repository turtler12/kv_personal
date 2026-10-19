#!/bin/bash
# Runs /root/fit_glm5_nu16.sh until it succeeds, at most 6 attempts. Every attempt is a fresh process that resumes from
# KVT_RESUME_ROOT (stage-1 moments, held-out NRMSE sums, stage-2 state). Logs are appended to /root/logs/fit_glm5_nu16.log.
for attempt in 1 2 3 4 5 6; do
  echo "=== fit attempt $attempt $(date -u)" | tee -a /root/logs/fit_glm5_nu16.log
  bash /root/fit_glm5_nu16.sh
  rc=$?
  echo "=== fit attempt $attempt exit $rc $(date -u)" | tee -a /root/logs/fit_glm5_nu16.log
  [ $rc -eq 0 ] && { echo FIT_DONE; exit 0; }
  [ -e /root/STOP_GLM5_NU16_RESTARTS ] && { echo "restarts stopped by /root/STOP_GLM5_NU16_RESTARTS"; exit $rc; }
  sleep 30
done
echo FIT_GAVE_UP; exit 1
