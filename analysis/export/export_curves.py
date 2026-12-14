# Export the training curves the paper figures need (read-only on the server). For every run with a finished u6000
# evaluation: the learning rate of the largest LoRA group at every logged update (metrics.jsonl logs every 10 updates;
# the last record per update wins), the validation-loss records, and every milestone evaluation's successes / episodes.
#   DATA_ROOT=<dataset folder> python3 export_curves.py > curves.json
# Group names differ between runs (the agent renames them); the role mapping is the one in lr_segments.py, plus
# 'A.*' / 'B.*' LoRA groups (M3) and the 22 numbered groups of the original OPAL Spatial s0 run and its replay: per
# trainable_parameters.json the LoRA parameters come first (q, k, v, o, gate, up, down, each lora_A then lora_B), so
# groups 0-13 are LoRA (even A, odd B) and 14-21 are the action heads. Five numbered groups use NUMERIC.
import json, os, re, sys

R = os.path.join(os.environ.get("DATA_ROOT", "."), "runs")
E = os.path.join(os.environ.get("DATA_ROOT", "."), "evals")
NUMERIC = {"0": "lora_A", "1": "lora_B", "2": "act_in", "3": "act_out", "4": "time"}


def roles_of(name, numbered=5):
    if name.isdigit() and numbered > 5:
        return (["lora_A", "lora_B"][int(name) % 2],) if int(name) <= 13 else ["head"]
    if re.match(r"A\.", name): return ["lora_A"]
    if re.match(r"B\.", name): return ["lora_B"]
    if name in ("expert_lora", "lora"): return ["lora_A", "lora_B"]
    if name == "action_heads": return ["act_in", "act_out", "time"]
    if name == "action_io": return ["act_in", "act_out"]
    if name in NUMERIC: return [NUMERIC[name]]
    if re.match(r"t(in|out)\.", name) or re.search(r"time", name): return ["time"]
    if re.match(r"in\.", name): return ["act_in"]
    if re.match(r"out\.", name): return ["act_out"]
    if re.search(r"act(ion)?_in", name): return ["act_in"]
    if re.search(r"act(ion)?_out", name): return ["act_out"]
    if re.search(r"lora_A|(^|\.)A$|\.A_", name): return ["lora_A"]
    if re.search(r"lora_B|(^|\.)B$|\.B_", name): return ["lora_B"]
    return []


LORA = {"lora_A", "lora_B"}
evals = os.listdir(E)
runs = sorted(d[:-len("_u6000_n50")] for d in evals
              if d.endswith("_u6000_n50") and os.path.exists(f"{E}/{d}/summary.json"))
out, notes = {}, []
for run in runs:
    lr, val, groups, unmapped = {}, {}, set(), set()
    f = f"{R}/{run}/metrics.jsonl"
    if os.path.exists(f):
        for line in open(f):
            try:
                o = json.loads(line)
            except Exception:
                continue
            u = o.get("update")
            if u is None:
                continue
            g = o.get("lr")
            if isinstance(g, dict) and g:
                groups.update(g)
                nb = sum(k.isdigit() for k in g)
                vals = [v for k, v in g.items() if isinstance(v, (int, float)) and LORA & set(roles_of(k, nb))]
                unmapped.update(k for k in g if not roles_of(k, nb))
                lr[u] = max(vals) if vals else None
            if "val_loss" in o:
                val[u] = [o["val_loss"], o.get("avg_val_loss")]
    else:
        notes.append(f"{run}: no metrics.jsonl")
    ms = {}
    pat = re.compile(re.escape(run) + r"_u(\d+)_n(\d+)$")
    for d in evals:
        m = pat.match(d)
        if m and os.path.exists(f"{E}/{d}/summary.json"):
            j = json.load(open(f"{E}/{d}/summary.json"))
            ms[int(m.group(1))] = [j["successes"], j["n"]]
    if unmapped:
        notes.append(f"{run}: groups with no role {sorted(unmapped)}")
    if any(v is None for v in lr.values()):
        notes.append(f"{run}: {sum(v is None for v in lr.values())} updates with no LoRA group")
    out[run] = {"lr": [[u, lr[u]] for u in sorted(lr)], "val": [[u] + val[u] for u in sorted(val)],
                "groups": sorted(groups), "milestones": {str(k): v for k, v in sorted(ms.items())}}
json.dump(out, sys.stdout, separators=(",", ":"))
print(f"exported {len(out)} runs", file=sys.stderr)
for n in notes:
    print("NOTE " + n, file=sys.stderr)
