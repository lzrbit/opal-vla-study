#!/usr/bin/env bash
# Smoke test 3 (2026-11-30): S4 (--avg-tau) and --stop-at, on Libero-10 with the lr8e-4 recipe. Its first 200 updates
# are inside the 500-update warmup, so their losses must equal e1_10_lr8e-4_s0's bit for bit.
#   A: S4 + probe (1 episode per task, Libero-10 states) + S3/S4 facts; a forced resume at u100
#      (--max-updates-this-run 100), a stop at u170 (--stop-at 170, not retried), then a launch without --stop-at
#      that continues to u200.
#   B: the same training with S4 straight to u200 (no probe, no resume). Both validate at the same updates
#      (--val-seed): every val_loss and avg_val_loss of A must equal B's, and so must the parameter averages.
#   bash scripts/b_smoke3.sh A >> $DATA_ROOT/logs/b_smoke3_A.log 2>&1      (tmux session lzr-opal2-b-smoke3a)
#   bash scripts/b_smoke3.sh B >> $DATA_ROOT/logs/b_smoke3_B.log 2>&1      (tmux session lzr-opal2-b-smoke3b)
set -uo pipefail
cd "$(dirname "$0")/.."
source env.sh
STATES=$DATA_ROOT/probe_states/libero_10_k10_s20261129.npz
COMMON="--suite libero_10 --steps 200 --batch 16 --grad-accum 1 --lr 8e-4 --warmup 500 --final-lr-fraction 0.1 \
  --weight-decay 0.01 --beta1 0.9 --beta2 0.95 --clip 1.0 --chunk 10 --n-action-steps 5 --lora-rank 32 \
  --lora-scope expert --data-seed 0 --holdout-per-task 2 --val-every 50 --val-frames 2048 --ckpt-every 250 \
  --milestone-every 100 --workers 8 --seed 0 --backend keep --avg-tau 250 --val-seed 20261130"
case "${1:-}" in
  A)
    run=$DATA_ROOT/runs/smoke_s4a_10
    mkdir -p "$run"
    A="--probe-states $STATES --probe-per-task 1 --probe-start 50 --probe-every 100 --facts s3 --max-updates-this-run 100"
    echo "[$(date '+%F %T')] smoke 3 A: attempts 1-2 (resume at u100, stop at u170)"
    python -m opal2.launch --min-free-gb 28 --window 10 --poll 60 --name smoke_s4a --mem-gb 18 -- \
      python -m opal2.train --run-dir "$run" $COMMON $A --stop-at 170 2>&1 | tee -a "$run/train.log"
    echo "[$(date '+%F %T')] smoke 3 A: launcher exit ${PIPESTATUS[0]} (76 expected); attempt 3 without --stop-at"
    python -m opal2.launch --min-free-gb 28 --window 10 --poll 60 --name smoke_s4a --mem-gb 18 -- \
      python -m opal2.train --run-dir "$run" $COMMON $A 2>&1 | tee -a "$run/train.log"
    echo "[$(date '+%F %T')] smoke 3 A: launcher exit ${PIPESTATUS[0]}" ;;
  B)
    run=$DATA_ROOT/runs/smoke_s4b_10
    mkdir -p "$run"
    # B_GPU pins B to a card: only GPU 7 has room for A's probe, and the launcher would give B the emptiest card
    python -m opal2.launch --min-free-gb 21 --window 10 --poll 60 --name smoke_s4b --mem-gb 18 ${B_GPU:+--gpu $B_GPU} -- \
      python -m opal2.train --run-dir "$run" $COMMON 2>&1 | tee -a "$run/train.log"
    echo "[$(date '+%F %T')] smoke 3 B: launcher exit ${PIPESTATUS[0]}" ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
echo "[$(date '+%F %T')] SMOKE DONE $1"
