#!/bin/bash
# Lead-VM helper for one pod of ~/.config/kvt/pods ('<name> <ssh args...>' per line):
#
#   pod.sh <name> ssh [cmd...]                       a shell (or one command) on the pod
#   pod.sh <name> deploy [branch]                    fetch + checkout + fast-forward the pod checkout (default lily), print HEAD
#   pod.sh <name> up <pipeline> [--hot DIR] [args]   start the runner detached (kvt up, else setsid nohup kvt run [args])
#   pod.sh <name> stop <pipeline> [--hot DIR]        pause every step under the run's hot root and stop its runner (kvt stop '*' --pause)
#   pod.sh <name> status <pipeline> [--hot DIR]      kvt status
#   pod.sh <name> logs <pipeline> [step glob] [--hot DIR] [-n LINES]   tail the runner log, or the newest step log
#
# Hot root / checkout: --hot / --checkout, else the matching line of ~/.config/kvt/runs
# ('<pod> <pipeline.toml> <hot root> [checkout dir]'), else /root/kvt and /root/kvc.
# deploy runs in the foreground with agent forwarding (ssh -A) for GitHub; it starts an agent with
# ~/.ssh/id_ed25519 when none holds a key.
set -uo pipefail
CONF="$HOME/.config/kvt"
NAME="${1:?usage: pod.sh <name> ssh|deploy|up|stop|status|logs ...}"
CMD="${2:-ssh}"
shift $(( $# >= 2 ? 2 : 1 ))
LINE=$(grep -v '^[[:space:]]*#' "$CONF/pods" 2>/dev/null | awk -v n="$NAME" '$1 == n {$1 = ""; print; exit}')
[ -n "$LINE" ] || { echo "pod $NAME not in $CONF/pods" >&2; exit 2; }
read -r -a SSHA <<< "$LINE"
SSHA=("${SSHA[@]/#\~/$HOME}")
SSH=(ssh -o ConnectTimeout=10 -o ControlMaster=auto -o "ControlPath=$HOME/.ssh/cm-%r@%h:%p" -o ControlPersist=10m)

PIPE="" HOT="" CHECKOUT="" GLOB="" LINES=80 EXTRA=()
if [ "$CMD" = up ] || [ "$CMD" = stop ] || [ "$CMD" = status ] || [ "$CMD" = logs ]; then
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

case "$CMD" in
  ssh)
    exec "${SSH[@]}" -t "${SSHA[@]}" "$@" ;;
  deploy)
    BRANCH="${1:-lily}"
    CHECKOUT="${CHECKOUT:-/root/kvc}"
    if ! ssh-add -l >/dev/null 2>&1; then
      eval "$(ssh-agent -s)" >/dev/null
      trap 'ssh-agent -k >/dev/null' EXIT
      ssh-add -q "$HOME/.ssh/id_ed25519" || exit 1
    fi
    "${SSH[@]}" -A "${SSHA[@]}" "set -e; cd $(q "$CHECKOUT"); git fetch -q origin $(q "$BRANCH"); \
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
[ -f \"\$f\" ] || f=\$KVT_HOT/_hot/runner.log; echo \"== \$f\"; tail -n $LINES \"\$f\""
    else
      remote "f=\$(find \"\$KVT_HOT/runs/$STEM/logs\" -name '*.log' -path $(q "*$GLOB*") -printf '%T@ %p\n' 2>/dev/null \
| sort -n | tail -1 | cut -d' ' -f2-); [ -n \"\$f\" ] || { echo no step log matches $(q "$GLOB") >&2; exit 1; }; \
echo \"== \$f\"; tail -n $LINES \"\$f\""
    fi ;;
  *)
    echo "unknown command $CMD (ssh|deploy|up|stop|status|logs)" >&2; exit 2 ;;
esac
