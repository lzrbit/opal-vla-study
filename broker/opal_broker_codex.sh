#!/usr/bin/env bash
# Serve OPAL agent decisions with Codex through the official `opal broker` (the Goal runs of the report:
# gpt-6-astra at effort xhigh).
#   ./opal_broker_codex.sh [high|xhigh]
# OPAL's Codex backend accepts effort high or xhigh and needs its own Codex home. Log in once, in your own terminal:
#   CODEX_HOME=~/.codex-opal codex login --device-auth
# For long runs we enlarged the model's context window in that home's configuration, outside the package, after the
# first Goal run lost its agent to context compaction (see the report's appendix on interrupted runs).
set -euo pipefail
cd "$(dirname "$0")"
HOST=${HOST:?set HOST to the ssh name of the GPU server}
MAILBOX=${MAILBOX:?set MAILBOX to the mailbox folder on the server}
VENV=${VENV:?set VENV to a virtual environment with opal-optimizer==0.3.10}
EFFORT=${1:-xhigh}
MODEL=${MODEL:-gpt-6-astra}
WORKDIR="$HOME/.opal/broker/opal-vla-codex-$(basename "$MAILBOX")"
mkdir -p "$WORKDIR" logs
LOG="logs/broker_$(date +%Y%m%d_%H%M%S)_codex.log"
CLEAN=(env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" SHELL="${SHELL:-/bin/bash}" LANG="${LANG:-en_US.UTF-8}"
       TMPDIR="${TMPDIR:-/tmp}" PATH="$VENV/bin:$(dirname "$(command -v codex)"):/usr/bin:/bin:/usr/sbin:/sbin")
"${CLEAN[@]}" opal doctor --backend codex 2>&1 | grep -q "isolated Codex login: ready" \
  || { echo "OPAL's Codex home is not logged in: CODEX_HOME=~/.codex-opal codex login --device-auth" >&2; exit 1; }
echo "serving $HOST:$MAILBOX with backend=codex model=$MODEL effort=$EFFORT; log: $PWD/$LOG"
exec "${CLEAN[@]}" opal broker "$MAILBOX" --ssh "$HOST" --backend codex --keep-serving \
  --model "$MODEL" --effort "$EFFORT" --workdir "$WORKDIR" >>"$LOG" 2>&1
