#!/usr/bin/env bash
# Phase P1 (Spatial main table): learning-rate sweep, seeds 3/4 for static and OPAL, replay seeds 1/2.
# Each training run gets its own tmux session plus one for its evaluation chain (lzr-opal2-p1-*).
# OPAL runs stay serial (one at a time on the broker): s3 and s4 start after the OPAL s2 run has finished;
# replay s2 likewise needs OPAL s2's final program.
set -uo pipefail
cd "$(dirname "$0")/.."
source env.sh
LOGS=$DATA_ROOT/logs
REPO=$PWD
wait_done() {  # until the run's train.log says the launcher finished it
  echo "until grep -q ': finished' $DATA_ROOT/runs/$1/train.log 2>/dev/null; do sleep 300; done;"
}
start() {  # session, delay seconds, prerequisite shell, command
  local name=$1 delay=$2 pre=$3 cmd=$4
  tmux has-session -t "lzr-opal2-p1-$name" 2>/dev/null && { echo "exists: $name"; return; }
  tmux new-session -d -s "lzr-opal2-p1-$name" "cd $REPO; sleep $delay; $pre $cmd"
  echo "started: $name"
}
train() {  # session suffix, delay, prerequisite, arm, seed
  local run=e1_spatial_$4_s$5
  start "$1" "$2" "$3" "bash scripts/e1_spatial.sh train $4 $5 > $LOGS/$run.log 2>&1"
  start "evals-$1" "$2" "" "bash scripts/e1_evals.sh $run > $LOGS/e1_evals_${4}_s$5.log 2>&1"
}
# learning-rate sweep first (it decides lr* for the tuned static arm)
train lr5e-5-s0 0 "" lr5e-5 0
train lr4e-4-s0 0 "" lr4e-4 0
# replay of OPAL s1's final program
train replay-s1 600 "" replay 1
# more seeds for the main comparison
train static-s3 900 "" static 3
train static-s4 1200 "" static 4
train opal-s34 0 "$(wait_done e1_spatial_opal_s2)" opal 3
start opal-s4 0 "$(wait_done e1_spatial_opal_s3)" \
  "bash scripts/e1_spatial.sh train opal 4 > $LOGS/e1_spatial_opal_s4.log 2>&1"
start evals-opal-s4 0 "" "bash scripts/e1_evals.sh e1_spatial_opal_s4 > $LOGS/e1_evals_opal_s4.log 2>&1"
train replay-s2 0 "$(wait_done e1_spatial_opal_s2)" replay 2
