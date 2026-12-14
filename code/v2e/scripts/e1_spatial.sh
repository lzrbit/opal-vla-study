#!/usr/bin/env bash
# Experiment 1: π0.5 base -> LIBERO LoRA post-training, static recipe vs official OPAL (same budget).
# The suite comes from SUITE (default libero_spatial; also libero_object, libero_goal, libero_10); run folders are
# runs/e1_<suite without "libero_">_<arm>_s<seed>, e.g. e1_spatial_opal_s0, e1_goal_static_s1.
#   bash scripts/e1_spatial.sh train static <seed>      static arm: opal.wrap(..., backend="keep") (no agent)
#   bash scripts/e1_spatial.sh train opal <seed>        OPAL arm: agent via mailbox (serve with ./opal_broker.sh)
#   bash scripts/e1_spatial.sh train static2x <seed>    control: static with peak LR 2e-4
#   bash scripts/e1_spatial.sh train lr<value> <seed>   control: static with peak LR <value>, e.g. lr5e-5, lr4e-4
#   bash scripts/e1_spatial.sh train replay <seed>      control: opal.replay of the same-seed OPAL run's final program
#   bash scripts/e1_spatial.sh train prog-<name> <seed> control: opal.replay of the program folder programs/<name>
#                                                       (edited copies of an OPAL program, for ablations / transfer)
#   bash scripts/e1_spatial.sh train opalp <seed>       OPAL + success probe + 2048 validation frames + S3 facts
#   bash scripts/e1_spatial.sh train opalp8x <seed>     the same from peak LR 8e-4 (opalp<k>x: k x 1e-4)
#   (any arm) EXTRA="<train.py arguments>" are appended, e.g. EXTRA="--avg-tau 250" (S4) or EXTRA="--stop-at 4000";
#   RUN_SUFFIX=<s> makes the run folder e1_<suite>_<arm>_s<seed><s> (another run of the same arm and seed);
#   PIN_GPU=<card> pins the job to one card (runs with a probe need a nearly empty card: keep others off it)
#   bash scripts/e1_spatial.sh eval <run> <milestone> <episodes-per-task>
#   bash scripts/e1_spatial.sh base <episodes-per-task>
# Run each line in its own tmux session (lzr-opal2-*). The launcher admits jobs by free GPU memory.
set -uo pipefail
cd "$(dirname "$0")/.."
source env.sh
SUITE=${SUITE:-libero_spatial}
TAG=${SUITE#libero_}
L="python -m opal2.launch --min-free-gb ${MIN_FREE_GB:-21} --window ${WINDOW:-10} --poll 60 ${PIN_GPU:+--gpu $PIN_GPU}"
RECIPE="--suite $SUITE --steps ${STEPS:-6000} --batch ${BATCH:-16} --grad-accum ${ACCUM:-1} --lr 1e-4 --warmup 500 \
  --final-lr-fraction 0.1 --weight-decay 0.01 --beta1 0.9 --beta2 0.95 --clip 1.0 --chunk 10 --n-action-steps 5 \
  --lora-rank 32 --lora-scope ${SCOPE:-expert} --data-seed 0 --holdout-per-task 2 --val-every 250 --val-frames 256 \
  --ckpt-every 250 --milestone-every 1000 --workers 8"

case "${1:-}" in
  train)
    arm=$2; seed=${3:-0}
    extra=""
    case "$arm" in
      static) backend=keep ;;
      opal) backend="mailbox:${MAILBOX:-$DATA_ROOT/mailbox}" ;;  # MAILBOX: a second broker for parallel OPAL runs
      opal2x) backend="mailbox:${MAILBOX:-$DATA_ROOT/mailbox}"; extra="--lr 2e-4" ;;  # OPAL on the tuned recipe
      opal4x) backend="mailbox:${MAILBOX:-$DATA_ROOT/mailbox}"; extra="--lr 4e-4" ;;  # OPAL from lr* of the sweep
      static2x) backend=keep; extra="--lr 2e-4" ;;  # tuned static baseline: twice the peak LR, everything else equal
      lr[0-9]*) backend=keep; extra="--lr ${arm#lr}" ;;  # learning-rate sweep of the static recipe
      replay) backend="replay:$DATA_ROOT/runs/e1_${TAG}_opal_s${seed}/opal" ;;  # OPAL's final program, no agent
      prog-*) backend="replay-program:$DATA_ROOT/programs/${arm#prog-}" ;;
      opalp|opalp[0-9]*x)  # S1+S2+S3 (2026-11-29/30): OPAL with the closed-loop success probe, 2048 validation
        # frames and the S3 facts in its task description; opalp<k>x starts from k x 1e-4 (opalp8x: 8e-4)
        backend="mailbox:${MAILBOX:-$DATA_ROOT/mailbox}"
        k=${arm#opalp}; k=${k%x}
        [ -n "$k" ] && extra="--lr ${k}e-4"
        extra="$extra --val-frames ${VAL_FRAMES:-2048} --probe-per-task ${PROBE_K:-8} --facts s3"
        extra="$extra --probe-states ${PROBE_STATES:-$DATA_ROOT/probe_states/${SUITE}_k10_s20261129.npz}" ;;
      *) echo "arm must be static, opal, opal2x, opal4x, static2x, lr<value>, replay, prog-<name>, opalp or opalp<k>x" >&2; exit 2 ;;
    esac
    extra="$extra ${EXTRA:-}"
    run=$DATA_ROOT/runs/e1_${TAG}_${arm}_s${seed}${RUN_SUFFIX:-}
    mkdir -p "$run"
    $L --name "e1_${TAG}_${arm}_s${seed}${RUN_SUFFIX:-}" --mem-gb ${MEM_GB:-18} -- \
      python -m opal2.train --run-dir "$run" $RECIPE $extra --seed "$seed" --backend "$backend" 2>&1 \
      | tee -a "$run/train.log"
    ;;
  eval)
    run=$2; ms=$3; per_task=${4:-50}
    adapter=$DATA_ROOT/runs/$run/milestones/u$(printf %06d "$ms")/adapter
    out=$DATA_ROOT/evals/${run}_u${ms}_n${per_task}
    # evals ~20.4 GB (ENVS=15) next to a training job (~15.4 GB) left < 3 GB and made it self-yield (opal4x 11-29 11:59):
    # evals never start on a card running one of our training jobs
    $L --not-with-training --name "eval_${run}_u${ms}" --mem-gb ${MEM_GB:-16} -- \
      python -m opal2.evaluate --adapter "$adapter" --suite "$SUITE" --episodes-per-task "$per_task" \
      --envs ${ENVS:-25} --out "$out" 2>&1 | tee -a "$out.log"
    ;;
  base)
    per_task=${2:-10}
    out=$DATA_ROOT/evals/base_${TAG}_n${per_task}
    $L --not-with-training --name "eval_base_${TAG}" --mem-gb ${MEM_GB:-16} -- \
      python -m opal2.evaluate --adapter none --suite "$SUITE" --episodes-per-task "$per_task" \
      --envs ${ENVS:-25} --out "$out" 2>&1 | tee -a "$out.log"
    ;;
  *) sed -n '2,16p' "$0"; exit 2 ;;
esac
