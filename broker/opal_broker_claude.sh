#!/usr/bin/env bash
# Serve the OPAL agent decisions of training runs on a GPU server with Claude Code on this workstation, through the
# official `opal broker` (this is how every Claude agent run of the report was served).
#   ./opal_broker_claude.sh                serve the mailbox $MAILBOX on $HOST with Claude Code
#   ./opal_broker_claude.sh keep           answer every decision with "keep the programs" (tests the path, no cost)
# Training runs use backend="mailbox:$MAILBOX" (scripts/e1_spatial.sh: MAILBOX=...). One broker serves one mailbox at a
# time; run one broker per mailbox for parallel agent runs. Keep the workstation awake and online while runs train.
# Run it from your own terminal: the broker uses your Claude Code login.
set -euo pipefail
cd "$(dirname "$0")"
HOST=${HOST:?set HOST to the ssh name of the GPU server}
MAILBOX=${MAILBOX:?set MAILBOX to the mailbox folder on the server, e.g. \$DATA_ROOT/mailbox}
VENV=${VENV:?set VENV to a virtual environment with opal-optimizer==0.3.10}
BACKEND=${1:-claude}
WORKDIR="$HOME/.opal/broker/opal-vla-$BACKEND-$(basename "$MAILBOX")"
mkdir -p "$WORKDIR" logs
LOG="logs/broker_$(date +%Y%m%d_%H%M%S)_$BACKEND.log"

# A clean environment, so that the CLI uses your own login and not one inherited from another session.
CLEAN=(env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" SHELL="${SHELL:-/bin/bash}" LANG="${LANG:-en_US.UTF-8}"
       TMPDIR="${TMPDIR:-/tmp}" PATH="$VENV/bin:$(dirname "$(command -v claude)"):/usr/bin:/bin:/usr/sbin:/sbin")

if [ "$BACKEND" = claude ]; then
  "${CLEAN[@]}" claude auth status 2>&1 | grep -q '"loggedIn": true' \
    || { echo "Claude Code is not logged in: run claude, then /login" >&2; exit 1; }
fi
echo "serving $HOST:$MAILBOX with backend=$BACKEND; log: $PWD/$LOG"
SERVE=(--keep-serving)
[ "$BACKEND" = keep ] && SERVE=()
# The report's settings: claude-opus-5-5 at effort high (OPAL's defaults at the time).
exec "${CLEAN[@]}" opal broker "$MAILBOX" --ssh "$HOST" --backend "$BACKEND" ${SERVE[@]+"${SERVE[@]}"} \
  --model claude-opus-5-5 --effort high --workdir "$WORKDIR" >>"$LOG" 2>&1
