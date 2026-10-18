#!/usr/bin/env bash
# usage: push.sh "<msg>" path... : commit explicit paths, rebase onto remote lily, push, pull on the pod
set -e
cd /home/xqsun/kv_cache
msg=$1; shift
git add -- "$@"
git commit -q -m "$msg

Co-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>" -- "$@"
eval "$(ssh-agent -s)" >/dev/null; ssh-add ~/.ssh/id_ed25519_github 2>/dev/null
R=ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git
git fetch -q $R lily
if ! git merge-base --is-ancestor FETCH_HEAD HEAD; then git rebase -q --autostash FETCH_HEAD; fi
git push -q $R HEAD:lily && echo "PUSHED $(git log --oneline -1)" || echo "PUSH FAILED"
[ "${PULL:-0}" = 1 ] && ssh -A -o ConnectTimeout=15 root@213.181.111.129 -p 19659 -i ~/.ssh/id_ed25519 "git -C /opt/kv_cache pull -q --ff-only $R lily && git -C /opt/kv_cache log --oneline -1"
ssh-agent -k >/dev/null
