#!/bin/bash
set -u
source /root/kvenv-glm.sh
mkdir -p ~/.ssh $KVT_QUEUE_DIR /root/kvt /root/logs
ssh-keygen -F '[ssh.github.com]:443' >/dev/null || ssh-keyscan -p 443 ssh.github.com >> ~/.ssh/known_hosts 2>/dev/null
C=/opt/kv_cache; REPO=ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git
if [ ! -d $C/.git ]; then
  git clone -q --filter=blob:none --no-checkout -b lily $REPO $C
  git -C $C sparse-checkout init --cone
  git -C $C sparse-checkout set kvt research configs docs tests tools sweeps
  git -C $C checkout -q lily
fi
git -C $C log --oneline -1
