# Export every finished u6000 n50 evaluation as per-episode successes (read-only on the server).
#   DATA_ROOT=<dataset folder> python3 export_u6000.py > u6000_episodes.json
# Output: {eval_name: [[task_id, init_state, seed, success_0_or_1], ...]} for evals with summary.json and 500 episodes.
import glob, json, os, sys
os.chdir(os.path.join(os.environ.get("DATA_ROOT", "."), "evals"))
out, skipped = {}, []
for d in sorted(glob.glob("*_u6000_n50")):
    if not os.path.exists(f"{d}/summary.json"):
        continue
    eps = []
    for f in sorted(glob.glob(f"{d}/task*.json")):
        for e in json.load(open(f))["episodes"]:
            eps.append([int(e["task_id"]), int(e["init_state"]), int(e["seed"]), int(bool(e["success"]))])
    if len(eps) != 500 or len({(a, b, c) for a, b, c, _ in eps}) != 500:
        skipped.append((d, len(eps)))
        continue
    out[d[:-len("_u6000_n50")]] = sorted(eps)
json.dump(out, sys.stdout, separators=(",", ":"))
print(f"exported {len(out)}, skipped {skipped}", file=sys.stderr)
