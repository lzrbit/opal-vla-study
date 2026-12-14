#!/usr/bin/env bash
# Second smoke round (after the code review fixes):
#  a. plain, 30 updates uninterrupted
#  b. plain, interrupted at 20 (retryable exit) and resumed to 30 by the launcher -> must equal (a): RNG + losses
#  c. OPAL keep backend, 30 updates -> must equal (a) step by step
set -uo pipefail
cd "$(dirname "$0")/.."
source env.sh
S=$DATA_ROOT/runs/smoke2_$(date +%m%d_%H%M)
mkdir -p "$S"
echo "smoke2 dir $S"
L="python -m opal2.launch --min-free-gb ${MIN_FREE_GB:-20} --window ${WINDOW:-5} --mem-gb ${MEM_GB:-14} --poll 30"
COMMON="--steps 30 --batch ${BATCH:-8} --workers 8 --val-every 10 --val-frames 64 --log-every 1 --ckpt-every 10"
$L --name s2_plain -- python -m opal2.train --run-dir "$S/plain" $COMMON --backend plain 2>&1 | tee "$S/plain.log"
$L --name s2_resume -- python -m opal2.train --run-dir "$S/resume" $COMMON --max-updates-this-run 20 \
   --backend plain 2>&1 | tee "$S/resume.log"
$L --name s2_keep -- python -m opal2.train --run-dir "$S/keep" $COMMON --backend keep 2>&1 | tee "$S/keep.log"
python - "$S" <<'EOF'
import json, sys, torch
from pathlib import Path
S = Path(sys.argv[1])
def losses(run):
    return {r["update"]: r["loss"] for r in map(json.loads, (S / run / "metrics.jsonl").read_text().splitlines())
            if "loss" in r and "update" in r}
a, b, c = losses("plain"), losses("resume"), losses("keep")
for name, x in (("resume", b), ("keep", c)):
    diff = [u for u in a if u in x and a[u] != x[u]]
    print(f"{name}: {len(x)} updates, {len(diff)} differ from plain; max |d| =",
          max((abs(a[u] - x[u]) for u in a if u in x), default=None), "first differing", diff[:5])
ra = torch.load(S / "plain/ckpt/u000030/trainer_state.pt", weights_only=False)["torch_rng"]
rb = torch.load(S / "resume/ckpt/u000030/trainer_state.pt", weights_only=False)["torch_rng"]
print("CPU RNG state at u30, plain vs resumed: equal =", torch.equal(ra, rb))
EOF
echo "SMOKE2 DONE $S"
