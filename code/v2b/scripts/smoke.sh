#!/usr/bin/env bash
# GPU smoke tests for opal2 (run inside tmux from the project root after `source env.sh`).
#  1. plain training, stopped after 20 updates (retryable exit) and resumed by the launcher to 30
#  2. plain vs OPAL keep backend, 20 updates each, per-update loss (must match)
#  3. evaluation throughput: base policy and the smoke adapter, 1 task x 10 episodes
set -uo pipefail
cd "$(dirname "$0")/.."
source env.sh
S=$DATA_ROOT/runs/smoke_$(date +%m%d_%H%M)
mkdir -p "$S"
echo "smoke dir $S"
L="python -m opal2.launch --min-free-gb ${MIN_FREE_GB:-26} --mem-gb ${MEM_GB:-20} --poll 60"
COMMON="--steps 30 --batch ${BATCH:-16} --workers 8 --val-every 10 --val-frames 64 --log-every 1"

$L --name smoke_resume -- python -m opal2.train --run-dir "$S/resume" $COMMON --ckpt-every 10 \
   --max-updates-this-run 20 --backend plain 2>&1 | tee "$S/resume.log"
# The launcher resumed after the retryable exit; a second plain run gives the run-to-run baseline.
$L --name smoke_plain -- python -m opal2.train --run-dir "$S/plain" $COMMON --steps 20 --ckpt-every 20 \
   --backend plain 2>&1 | tee "$S/plain.log"
$L --name smoke_keep -- python -m opal2.train --run-dir "$S/keep" $COMMON --steps 20 --ckpt-every 20 \
   --backend keep 2>&1 | tee "$S/keep.log"
$L --name smoke_eval_base --mem-gb 16 -- python -m opal2.evaluate --adapter none --tasks 0 \
   --episodes-per-task 10 --envs 10 --out "$S/eval_base" 2>&1 | tee "$S/eval_base.log"
$L --name smoke_eval_lora --mem-gb 16 -- python -m opal2.evaluate --adapter "$S/resume/ckpt/u000030/adapter" \
   --tasks 0 --episodes-per-task 10 --envs 10 --out "$S/eval_lora" 2>&1 | tee "$S/eval_lora.log"
echo "SMOKE DONE $S"
