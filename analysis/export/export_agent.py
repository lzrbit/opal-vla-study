# Export the agent's side of every OPAL run for the report's agent figures (read-only on the server).
#   DATA_ROOT=<dataset folder> python3 export_agent.py > agent_runs.json
# Per run with an opal/ folder and at least one program change: the decision events (requested / applied, with the
# files changed, cost and agent time), the agent's reply text for every decision, the program versions it wrote
# (updater.py, analysis.py), its final NOTES.md, and the learning rate of every parameter group at every logged update.
import glob, json, os, sys

R = os.path.join(os.environ.get("DATA_ROOT", "."), "runs")
out, notes = {}, []
for d in sorted(glob.glob(f"{R}/*/opal")):
    run = d.split("/")[-2]
    progs = sorted(glob.glob(f"{d}/programs/v*"))
    if len(progs) < 2:
        continue  # fixed recipes run through OPAL's wrapper with no agent edits
    ev = []
    for line in open(f"{d}/events.jsonl"):
        try:
            ev.append(json.loads(line))
        except Exception:
            pass
    dec = {}
    for k in sorted(glob.glob(f"{d}/decisions/*")):
        try:
            r = json.load(open(f"{k}/response.json"))
        except Exception as e:
            notes.append(f"{run} {k[-3:]}: {e}")
            continue
        dec[k.split("/")[-1]] = {"k": r.get("k"), "requested_at": r.get("requested_at"), "text": r.get("text"),
                                 "files_written": sorted((r.get("files") or {}).keys()), "cost_usd": r.get("cost_usd"),
                                 "seconds": r.get("seconds"), "errors": r.get("errors")}
    programs = {}
    for p in progs:
        v = p.split("/")[-1]
        programs[v] = {f: open(f"{p}/{f}").read() for f in ("updater.py", "analysis.py") if os.path.exists(f"{p}/{f}")}
    lr = []
    if os.path.exists(f"{R}/{run}/metrics.jsonl"):
        last = {}
        for line in open(f"{R}/{run}/metrics.jsonl"):
            try:
                o = json.loads(line)
            except Exception:
                continue
            if o.get("update") is not None and isinstance(o.get("lr"), dict):
                last[o["update"]] = o["lr"]
        lr = [[u, last[u]] for u in sorted(last)]
    nf = f"{d}/workspace/NOTES.md"
    final = open(f"{d}/FINAL").read().strip() if os.path.exists(f"{d}/FINAL") else None
    out[run] = {"events": ev, "decisions": dec, "programs": programs, "final_version": final,
                "notes_md": open(nf).read() if os.path.exists(nf) else None, "lr_groups": lr}
json.dump(out, sys.stdout, separators=(",", ":"))
print(f"exported {len(out)} runs", file=sys.stderr)
for n in notes:
    print("NOTE " + n, file=sys.stderr)
