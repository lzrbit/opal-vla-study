#!/usr/bin/env bash
# Evaluation chain for one E1 run: waits for each milestone adapter, then evaluates it through the launcher.
#   bash scripts/e1_evals.sh <run> [milestone:episodes-per-task ...]
# Default: u2000 and u4000 at 20 per task (200 episodes), u6000 at 50 per task (500 episodes, the primary number).
set -uo pipefail
cd "$(dirname "$0")/.."
source env.sh
run=$1; shift
specs=("$@"); [ ${#specs[@]} -eq 0 ] && specs=(6000:50 2000:20 4000:20)
for spec in "${specs[@]}"; do
  ms=${spec%%:*}; n=${spec##*:}
  adapter=$DATA_ROOT/runs/$run/milestones/u$(printf %06d "$ms")/adapter
  until [ -f "$adapter/adapter_model.safetensors" ]; do sleep 300; done
  out=$DATA_ROOT/evals/${run}_u${ms}_n${n}
  for attempt in 1 2 3; do  # an evaluation counts only once its summary exists
    [ -f "$out/summary.json" ] && break
    [ $attempt -gt 1 ] && { echo "[$(date '+%F %T')] $run u$ms: no summary; attempt $attempt"; sleep 120; }
    bash scripts/e1_spatial.sh eval "$run" "$ms" "$n"
  done
  [ -f "$out/summary.json" ] || echo "EVAL FAILED $run u$ms"
done
echo "EVALS DONE $run"
