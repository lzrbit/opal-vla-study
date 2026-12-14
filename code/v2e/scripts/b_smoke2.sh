#!/usr/bin/env bash
# Smoke test 2, rerun (2026-11-30). The first run (b_smoke.sh part 2) yielded at u79: its first probe, next to a 16 GB
# neighbour, left 2.75 GB free on the card, and the card watch took that for a growing neighbour. train.py now makes
# the watch probe-aware (a low reading during a probe aborts only the probe) and asks for more room before a probe.
# Same 300-update static run (three probes of 2 episodes per task, 2048 validation frames, one forced resume at u150)
# in a new run folder, on a card with room for the training and a probe: >= 28 GB free (training ~15.4 GB, probe
# ~7.5 GB, the 3 GB yield threshold, margin). The high-priority evaluations are all done: no quiet-moment gate.
#   bash scripts/b_smoke2.sh >> $DATA_ROOT/logs/b_smoke2.log 2>&1      (in tmux session lzr-opal2-b-smoke2)
set -uo pipefail
cd "$(dirname "$0")/.."
source env.sh
STATES=$DATA_ROOT/probe_states/libero_spatial_k10_s20261129.npz
run=$DATA_ROOT/runs/smoke_s1b_spatial_static
mkdir -p "$run"
echo "[$(date '+%F %T')] smoke 2 rerun (probe-aware card watch)"
python -m opal2.launch --min-free-gb 28 --window 10 --poll 60 --name smoke_s1b_train --mem-gb 18 -- \
  python -m opal2.train --run-dir "$run" --suite libero_spatial --steps 300 --batch 16 --grad-accum 1 --lr 1e-4 \
  --warmup 500 --final-lr-fraction 0.1 --weight-decay 0.01 --beta1 0.9 --beta2 0.95 --clip 1.0 --chunk 10 \
  --n-action-steps 5 --lora-rank 32 --lora-scope expert --data-seed 0 --holdout-per-task 2 --val-every 50 \
  --val-frames 2048 --ckpt-every 250 --milestone-every 1000 --workers 8 --seed 0 --backend keep \
  --probe-states "$STATES" --probe-per-task 2 --probe-start 50 --probe-every 100 --max-updates-this-run 150 \
  2>&1 | tee -a "$run/train.log"
echo "[$(date '+%F %T')] SMOKE DONE"
