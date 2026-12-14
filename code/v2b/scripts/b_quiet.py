"""Exit 0 when a low-priority job may take a card now: none of our launchers is waiting (for a slot or for a card),
and every high-priority training that has finished already has its u6000 evaluation started (its chain sleeps up to
5 minutes before asking for a card, so "nobody is waiting" alone is not enough). Prints the reason otherwise.

A launcher is waiting when it has no child process. (The slot files cannot tell: launch.acquire_slot takes a slot
without rewriting its .json, which keeps the previous holder's name and card until a card is chosen.)"""
import subprocess
import sys
from pathlib import Path

D = Path("/data/lzr/NTU-OPAL/v2")
HIGH = ["e1_10_static_s0", "e1_10_opal_s0", "e1_10_lr8e-4_s0", "e1_spatial_prog-opal4x-asis_s0",
        "e1_spatial_prog-opal4x-nocuts_s0", "e1_spatial_prog-opal4x-nocuts-heads_s0",
        "e1_spatial_prog-opal4x-nocuts-heads-noavg_s0"]


def lines(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.split("\n")


waiting = []
for row in lines(["ps", "-eo", "pid=,args="]):
    pid, _, args = row.strip().partition(" ")
    if not args.startswith("python") or " -m opal2.launch " not in args:
        continue
    if not any(l.strip() for l in lines(["pgrep", "-P", pid])):
        name = args.split("--name ", 1)[1].split(" ", 1)[0] if "--name " in args else "?"
        waiting.append(name)
pending = [r for r in HIGH if (D / "runs" / r / "done.json").exists() and not (D / "evals" / f"{r}_u6000_n50").exists()]
# 2026-11-30 01:30: a smoke job admitted while a high-priority training still runs would wait for a card (launch.py
# admits by a 10-minute window of the launcher's own samples) and then win it against the u6000 evaluation that
# starts later; so the smoke tests wait until every high-priority training has finished
running = [r for r in HIGH if not (D / "runs" / r / "done.json").exists()]
reasons = []
if running:
    reasons.append(f"high-priority trainings still running: {running}")
if waiting:
    reasons.append(f"launchers waiting: {waiting}")
if pending:
    reasons.append(f"finished, u6000 evaluation not started: {pending}")
print("quiet" if not reasons else "; ".join(reasons), flush=True)
sys.exit(1 if reasons else 0)
