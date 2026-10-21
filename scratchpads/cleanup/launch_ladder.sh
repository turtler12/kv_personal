#!/bin/bash
# Lead-side launcher for the Qwen ladder on a fresh multi-GPU RunPod pod (run on the lead VM):
#   bash scratchpads/cleanup/launch_ladder.sh <IP> <PORT> [--plan-only]
# 1. ssh-agent with the VM key (it is the one registered on GitHub), forwarded so the pod can clone lily over 443;
# 2. on the pod: clone lily to /root/kvc (pod_setup.sh does it), copy optional secrets, pod_setup.sh --no-run
#    (venv from the /workspace env artifact, pinned weights into /dev/shm, restore data/, scorer envs, plan);
# 3. unless --plan-only, pod_setup.sh then starts the runner detached itself.
# The pipeline is configs/pipelines/ladder-qwen1.7b.toml as committed on lily (screen_suite / screen_n / full select the pass).
set -euo pipefail
IP=$1; PORT=$2; MODE=${3:-}
PIPE=configs/pipelines/ladder-qwen1.7b.toml
eval "$(ssh-agent -s)" > /dev/null
trap 'ssh-agent -k > /dev/null' EXIT
ssh-add -q ~/.ssh/id_ed25519
SSH="ssh -A -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ServerAliveInterval=30 -p $PORT -i $HOME/.ssh/id_ed25519 root@$IP"

$SSH 'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sort | uniq -c; df -h / /dev/shm /workspace | tail -n 3; free -g | sed -n 2p'
$SSH 'ssh -o StrictHostKeyChecking=accept-new -T -p 443 git@ssh.github.com 2>&1 | head -n 1'          # GitHub via forwarding
# Optional secrets (the screen pass needs none; the full core13 pass needs the OpenRouter key for the QMSum judge).
[ -s ~/.openrouter_key ] && $SSH 'umask 077; cat > ~/.openrouter_key' < ~/.openrouter_key
[ -s ~/.cache/huggingface/token ] && $SSH 'mkdir -p ~/.cache/huggingface && umask 077 && cat > ~/.cache/huggingface/token' < ~/.cache/huggingface/token
# pod_setup.sh is fetched from lily itself (the pod has no checkout yet).
$SSH "[ -d /root/kvc/.git ] || git clone -q --branch lily ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git /root/kvc; cd /root/kvc && git pull -q --ff-only && git log --oneline -1"
if [ "$MODE" = "--plan-only" ]; then
  $SSH "cd /root/kvc && bash scripts/pod_setup.sh $PIPE --no-run 2>&1 | tail -n 25"; exit 0
fi
# pod_setup.sh: venv, weights || restore, scorer envs, plan, then `kvt run` detached (log $KVT_HOT/_hot/runner.log).
$SSH "cd /root/kvc && bash scripts/pod_setup.sh $PIPE 2>&1 | tail -n 25"
echo "watch: ssh -p $PORT root@$IP 'cd /root/kvc && source scripts/env.sh && python -m kvt status $PIPE'"
