"""Paper tables for E1: success per arm and seed, and paired comparisons against a reference arm.
    python3 scripts/aggregate.py [--suite spatial] [--ms 6000] [--n 50] [--ref opal] [--evals DIR]
Pairs are the same (task, initial state) episodes of two runs with the same seed (the evaluation seed of an episode
depends only on its initial state). Per seed: exact McNemar test on the discordant pairs. Across seeds: mean of the
per-seed differences with a t interval, and the exact McNemar test on the discordant pairs pooled over seeds.
Standard library only, so it runs with the system python3.
"""
import argparse
import json
import math
import re
import statistics
from pathlib import Path

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2**n)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (mid - half, mid + half)


def load(folder):
    out = {}
    for f in sorted(folder.glob("task*.json")):
        for ep in json.loads(f.read_text())["episodes"]:
            out[(ep["task_id"], ep["init_state"])] = bool(ep["success"])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="spatial")
    p.add_argument("--ms", type=int, default=6000)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--ref", default="opal")
    p.add_argument("--evals", default="/data/lzr/NTU-OPAL/v2/evals")
    a = p.parse_args()
    pat = re.compile(rf"^e1_{a.suite}_(.+)_s(\d+)_u{a.ms}_n{a.n}$")
    runs = {}  # arm -> seed -> {(task, init): success}
    for d in sorted(Path(a.evals).iterdir()):
        m = pat.match(d.name)
        if m and (d / "summary.json").exists():
            runs.setdefault(m.group(1), {})[int(m.group(2))] = load(d)
    if not runs:
        raise SystemExit("no finished evaluations")
    seeds = sorted({s for arm in runs.values() for s in arm})
    print(f"## {a.suite}, update {a.ms}, {a.n} episodes per task\n")
    print("| arm | " + " | ".join(f"s{s}" for s in seeds) + " | mean ± sd |")
    print("|---|" + "---|" * (len(seeds) + 1))
    for arm in sorted(runs, key=lambda x: (x != a.ref, x)):
        cells, rates = [], []
        for s in seeds:
            r = runs[arm].get(s)
            if r is None:
                cells.append("–")
                continue
            k, n = sum(r.values()), len(r)
            lo, hi = wilson(k, n)
            rates.append(k / n)
            cells.append(f"{100 * k / n:.1f} [{100 * lo:.0f}, {100 * hi:.0f}]")
        sd = statistics.stdev(rates) if len(rates) > 1 else 0.0
        print(f"| {arm} | " + " | ".join(cells) + f" | {100 * statistics.mean(rates):.1f} ± {100 * sd:.1f} |")
    if a.ref not in runs:
        return
    print(f"\n### {a.ref} minus each arm, paired by seed and episode\n")
    print("| arm | seeds | per-seed difference (pp; b/c; McNemar p) | mean diff [95% t] | pooled b/c | pooled p |")
    print("|---|---|---|---|---|---|")
    for arm in sorted(runs):
        if arm == a.ref:
            continue
        diffs, parts, B, C = [], [], 0, 0
        for s in seeds:
            x, y = runs[a.ref].get(s), runs[arm].get(s)
            if x is None or y is None:
                continue
            keys = x.keys() & y.keys()
            b = sum(x[k] and not y[k] for k in keys)
            c = sum(y[k] and not x[k] for k in keys)
            diffs.append(100 * (b - c) / len(keys))
            B, C = B + b, C + c
            parts.append(f"s{s} {diffs[-1]:+.1f} ({b}/{c}; {mcnemar_p(b, c):.1g})")
        if not diffs:
            continue
        mean = statistics.mean(diffs)
        if len(diffs) > 1:
            half = T975.get(len(diffs) - 1, 1.96) * statistics.stdev(diffs) / math.sqrt(len(diffs))
            ci = f"{mean:+.1f} [{mean - half:+.1f}, {mean + half:+.1f}]"
        else:
            ci = f"{mean:+.1f}"
        print(f"| {arm} | {len(diffs)} | " + "; ".join(parts) + f" | {ci} | {B}/{C} | {mcnemar_p(B, C):.2g} |")


if __name__ == "__main__":
    main()
