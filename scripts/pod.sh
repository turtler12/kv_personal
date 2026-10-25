#!/bin/bash
# Lead-VM helper for one pod of ~/.config/kvt/pods ('<name> <ssh args...>' per line):
#
#   pod.sh <name> ssh [cmd...]                       a shell (or one command) on the pod
#   pod.sh <name> setup <pipeline...> [args]        new pod: clone / update the checkout + scripts/pod_setup.sh (foreground)
#   pod.sh <name> deploy [branch]                    fetch + checkout + fast-forward the pod checkout (default lily), print HEAD
#   pod.sh <name> up <pipeline> [--hot DIR] [args]   start the runner detached (kvt up, else setsid nohup kvt run [args])
#   pod.sh <name> stop <pipeline> [--hot DIR]        pause every step under the run's hot root and stop its runner (kvt stop '*' --pause)
#   pod.sh <name> status <pipeline> [--hot DIR]      kvt status
#   pod.sh <name> logs <pipeline> [step glob] [--hot DIR] [-n LINES]   tail the runner log, or the newest step log
#   pod.sh <name> plots <pipeline> [DIR]              copy the pipeline's plots (<durable>/final_plots from `kvt plot
#                                                    --export`, else runs/<p>/plots) to DIR (default ~/kv_cache/final_plots)
#
# Hot root / checkout: --hot / --checkout, else the matching line of ~/.config/kvt/runs
# ('<pod> <pipeline.toml> <hot root> [checkout dir]'), else /root/kvt and /root/kvc.
# setup / deploy run in the foreground with agent forwarding (ssh -A) for GitHub; they start an agent with
# ~/.ssh/id_ed25519 when none holds a key. setup takes KVT_BRANCH (default lily) and pod_setup.sh's flags.
set -uo pipefail
CONF="$HOME/.config/kvt"
NAME="${1:?usage: pod.sh <name> ssh|setup|deploy|up|stop|status|logs|plots ...}"
CMD="${2:-ssh}"
shift $(( $# >= 2 ? 2 : 1 ))
LINE=$(grep -v '^[[:space:]]*#' "$CONF/pods" 2>/dev/null | awk -v n="$NAME" '$1 == n {$1 = ""; print; exit}')
[ -n "$LINE" ] || { echo "pod $NAME not in $CONF/pods" >&2; exit 2; }
read -r -a SSHA <<< "$LINE"
SSHA=("${SSHA[@]/#\~/$HOME}")
SSH=(ssh -o ConnectTimeout=10 -o ControlMaster=auto -o "ControlPath=$HOME/.ssh/cm-%r@%h:%p" -o ControlPersist=10m)
SSHA_FWD=(ssh -o ConnectTimeout=10 -o ControlPath=none -A)   # agent forwarding never works over a shared master

PIPE="" HOT="" CHECKOUT="" GLOB="" LINES=80 EXTRA=()
if [ "$CMD" = up ] || [ "$CMD" = stop ] || [ "$CMD" = status ] || [ "$CMD" = logs ] || [ "$CMD" = plots ]; then
  PIPE="${1:?pod.sh $NAME $CMD <pipeline.toml> ...}"; shift
  while [ $# -gt 0 ]; do
    case "$1" in
      --hot) HOT="$2"; shift ;;
      --checkout) CHECKOUT="$2"; shift ;;
      -n) LINES="$2"; shift ;;
      *) if [ "$CMD" = logs ] && [ -z "$GLOB" ]; then GLOB="$1"; else EXTRA+=("$1"); fi ;;
    esac
    shift
  done
  RUN=$(grep -v '^[[:space:]]*#' "$CONF/runs" 2>/dev/null | awk -v n="$NAME" -v p="$PIPE" \
    '$1 == n && ($2 == p || $2 ~ ("(^|/)" p "(\\.toml)?$")) {print $2, $3, $4; exit}')
  read -r RUN_PIPE RUN_HOT RUN_CO <<< "$RUN"
  PIPE="${RUN_PIPE:-$PIPE}"
  HOT="${HOT:-${RUN_HOT:-/root/kvt}}"
  CHECKOUT="${CHECKOUT:-${RUN_CO:-/root/kvc}}"
fi
STEM=$(basename "$PIPE" .toml)
q() { printf '%q' "$1"; }
# Remote prologue: the run's roots and venv (the hot root's own, else the default one).
ENV="cd $(q "$CHECKOUT") && export KVT_HOT=$(q "$HOT") && source scripts/env.sh >/dev/null && \
{ [ -x \"\$UV_PROJECT_ENVIRONMENT/bin/python\" ] || export PATH=/root/kvt/_hot/venv/bin:\$PATH; }"
remote() { "${SSH[@]}" "${SSHA[@]}" "$ENV && $1"; }
agent() {
  if ! ssh-add -l >/dev/null 2>&1; then
    eval "$(ssh-agent -s)" >/dev/null
    trap 'ssh-agent -k >/dev/null' EXIT
    ssh-add -q "$HOME/.ssh/id_ed25519" || exit 1
  fi
}

case "$CMD" in
  ssh)
    exec "${SSH[@]}" -t "${SSHA[@]}" "$@" ;;
  setup)
    [ $# -gt 0 ] || { echo "usage: pod.sh $NAME setup <pipeline.toml> [...] [pod_setup.sh flags]" >&2; exit 2; }
    agent
    CO=/root/kvc BR="${KVT_BRANCH:-lily}"
    for ((i = 1; i <= $#; i++)); do [ "${!i}" = --checkout ] && { j=$((i + 1)); CO="${!j}"; }; done
    ARGS=$(printf '%q ' "$@")
    exec "${SSHA_FWD[@]}" -t "${SSHA[@]}" "export KVT_BRANCH=$(q "$BR"); [ -d $(q "$CO")/.git ] || \
git clone -q --branch $(q "$BR") ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git $(q "$CO") || exit 1; \
bash $(q "$CO")/scripts/pod_setup.sh $ARGS" ;;
  deploy)
    BRANCH="${1:-lily}"
    CHECKOUT="${CHECKOUT:-/root/kvc}"
    agent
    "${SSHA_FWD[@]}" "${SSHA[@]}" "set -e; cd $(q "$CHECKOUT"); git fetch -q origin $(q "$BRANCH"); \
git checkout -q $(q "$BRANCH"); git merge -q --ff-only $(q "origin/$BRANCH"); git log -1 --format='%h %s (%cr)'" ;;
  up)
    LOG="\$KVT_HOT/_hot/runner-$STEM.log"
    ARGS=""
    [ ${#EXTRA[@]} -gt 0 ] && ARGS=$(printf '%q ' "${EXTRA[@]}")
    remote "if python -m kvt up --help >/dev/null 2>&1; then python -m kvt up $(q "$PIPE") $ARGS; else \
setsid nohup python -m kvt run $(q "$PIPE") $ARGS > $LOG 2>&1 < /dev/null & echo \"runner pid \$! log $LOG\"; fi" ;;
  stop)
    remote "python -m kvt stop '*' --pause; sleep 2; python -m kvt status $(q "$PIPE") | head -1" ;;
  status)
    remote "python -m kvt status $(q "$PIPE")" ;;
  logs)
    if [ -z "$GLOB" ]; then
      # the runner's stdout (its pid from status.json), else kvt up's / pod_setup's log
      remote "pid=\$(grep -o '\"runner_pid\": *\"\\?[0-9]*' \"\$KVT_HOT/runs/$STEM/status.json\" 2>/dev/null | grep -o '[0-9]*\$'); \
f=\$(readlink \"/proc/\${pid:-0}/fd/1\" 2>/dev/null); [ -f \"\$f\" ] || f=\$KVT_HOT/_hot/runner-$STEM.log; \
[ -f \"\$f\" ] || f=\$(ls -t \$KVT_HOT/_hot/runner-*$STEM*.log 2>/dev/null | head -1); [ -f \"\$f\" ] || f=\$KVT_HOT/_hot/runner.log; echo \"== \$f\"; tail -n $LINES \"\$f\""
    else
      remote "f=\$(find \"\$KVT_HOT/runs/$STEM/logs\" -name '*.log' -path $(q "*$GLOB*") -printf '%T@ %p\n' 2>/dev/null \
| sort -n | tail -1 | cut -d' ' -f2-); [ -n \"\$f\" ] || { echo no step log matches $(q "$GLOB") >&2; exit 1; }; \
echo \"== \$f\"; tail -n $LINES \"\$f\""
    fi ;;
  plots)
    DEST="${EXTRA[0]:-$HOME/kv_cache/final_plots}"
    mkdir -p "$DEST"
    remote "d=\$KVT_DURABLE/final_plots; if timeout 20 ls \$d/$(q "$STEM")-*.png >/dev/null 2>&1; then \
cd \$d && tar -cf - $(q "$STEM")-*; else cd \$KVT_HOT/runs/$(q "$STEM")/plots && \
tar --transform $(q "s|^|$STEM-|") -cf - *.png; fi" | tar -xvf - -C "$DEST" | sed "s|^|$DEST/|" ;;
  *)
    echo "unknown command $CMD (ssh|setup|deploy|up|stop|status|logs|plots)" >&2; exit 2 ;;
esac
