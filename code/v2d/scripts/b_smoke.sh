#!/usr/bin/env bash
# S1/S2 smoke tests (2026-11-29), from the v2b checkout, each started only while scripts/b_quiet.py says no job of
# ours is waiting for a card (they must not delay the Libero-10 and A0-A3 u6000 evaluations):
#  1. calibration: the probe (8 episodes per task from the probe states, LoRA not merged, as during training) of three
#     finished adapters whose test success is known: lr8e-4 s0 71.4%, OPAL s0 45.6%, static s0 32.2% (u6000, n50);
#  2. a 300-update static run (seed 0, the e1 recipe) with three probes of 2 episodes per task, 2048 validation frames
#     (validation every ~50 updates, so that there are three probes) and one forced resume (--max-updates-this-run
#     150): memory, time, the accuracy reaching OPAL (keep backend), and training losses equal to
#     e1_spatial_static_s0's (validation and probe restore the random state).
#   bash scripts/b_smoke.sh >> $DATA_ROOT/logs/b_smoke.log 2>&1      (in tmux session lzr-opal2-b-smoke)
set -uo pipefail
cd "$(dirname "$0")/.."
source env.sh
STATES=$DATA_ROOT/probe_states/libero_spatial_k10_s20261129.npz
OUT=$DATA_ROOT/probe_checks
mkdir -p "$OUT"
quiet() {
  until python scripts/b_quiet.py >> "$OUT/quiet.log" 2>&1; do sleep 120; done
  sleep 600  # still quiet ten minutes later
  python scripts/b_quiet.py >> "$OUT/quiet.log" 2>&1
}

echo "[$(date '+%F %T')] waiting for a quiet moment (calibration)"
until quiet; do :; done
cmds=""
for run in e1_spatial_lr8e-4_s0 e1_spatial_opal_s0 e1_spatial_static_s0; do
  res=$OUT/${run}_u6000_k8.json
  [ -f "$res" ] && continue
  cmds="$cmds python -m opal2.probe check --suite libero_spatial --states $STATES --per-task 8 \
    --adapter $DATA_ROOT/runs/$run/milestones/u006000/adapter --out $res &&"
done
if [ -n "$cmds" ]; then
  python -m opal2.launch --min-free-gb 18 --window 10 --poll 60 --not-with-training --name smoke_probe_check \
    --mem-gb 12 -- bash -c "$cmds true"
fi

echo "[$(date '+%F %T')] waiting for a quiet moment (training)"
until quiet; do :; done
run=$DATA_ROOT/runs/smoke_s1_spatial_static
mkdir -p "$run"
python -m opal2.launch --min-free-gb 21 --window 10 --poll 60 --name smoke_s1_train --mem-gb 18 -- \
  python -m opal2.train --run-dir "$run" --suite libero_spatial --steps 300 --batch 16 --grad-accum 1 --lr 1e-4 \
  --warmup 500 --final-lr-fraction 0.1 --weight-decay 0.01 --beta1 0.9 --beta2 0.95 --clip 1.0 --chunk 10 \
  --n-action-steps 5 --lora-rank 32 --lora-scope expert --data-seed 0 --holdout-per-task 2 --val-every 50 \
  --val-frames 2048 --ckpt-every 250 --milestone-every 1000 --workers 8 --seed 0 --backend keep \
  --probe-states "$STATES" --probe-per-task 2 --probe-start 50 --probe-every 100 --max-updates-this-run 150 \
  2>&1 | tee -a "$run/train.log"
echo "[$(date '+%F %T')] SMOKE DONE"
