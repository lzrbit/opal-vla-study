# Shared data access and paired statistics for the paper figures and tables.
# Data: data/u6000_episodes.json, exported from the server by data/export_u6000.py
# (every finished u6000 evaluation, 500 episodes each: 10 tasks x 50 fixed initial states).
import json
import math
import statistics
from pathlib import Path

FIG_DIR = Path(__file__).resolve().parent
EPISODES = FIG_DIR / "data" / "u6000_episodes.json"

SUITES = [("spatial", "Spatial"), ("object", "Object"), ("l10", "LIBERO-10"), ("goal", "Goal")]
SUITE_NAME = dict(SUITES)
ARM_ORDER = ["default", "opal", "info", "tuned", "replay", "b2"]

# OPAL+Info (S1-S4) was developed on these two seeds, so its results there are in-sample.
DEV_SEEDS = {("spatial", 0), ("l10", 0)}
DEV_RUNS = {("spatial", "info", 0), ("l10", "info", 0)}


def _runs():
    r = {}
    for k in range(5):
        r["spatial", "default", k] = f"e1_spatial_static_s{k}"          # cosine, peak 1e-4
        r["spatial", "opal", k] = f"e1_spatial_opal_s{k}"                # official OPAL, from Default
    for k in range(3):
        r["spatial", "info", k] = f"e1_spatial_opalp_s{k}_s4"            # OPAL+Info (S1-S4)
        r["spatial", "tuned", k] = f"e1_spatial_lr8e-4_s{k}"             # cosine, peak 8e-4
        r["spatial", "replay", k] = f"e1_spatial_prog-s14x-spatial-s{k}_s{k}"   # own-seed S1-S4 program, scaled
        r["object", "tuned", k] = f"e1_object_lr8e-4_s{k}"
        r["object", "replay", k] = f"e1_object_prog-s14x-object-s0_s{k}"  # the s0 program on every seed
        r["object", "b2", k] = f"e1_object_opalp8x_s{k}_s4"               # OPAL+Info from the tuned recipe
    r["spatial", "b2", 1] = "e1_spatial_opalp8x_s1_s4"
    r["object", "default", 0] = "e1_object_static_s0"
    r["object", "opal", 0] = "e1_object_opal_s0"
    r["object", "info", 0] = "e1_object_opalp_s0_s4"
    r["l10", "default", 0] = "e1_10_static_s0"
    r["l10", "opal", 0] = "e1_10_opal_s0"
    r["l10", "info", 0] = "e1_10_opalp_s0"
    r["l10", "b2", 0] = "e1_10_opalp8x_s0_s4"
    for k in range(2):
        r["l10", "tuned", k] = f"e1_10_lr8e-4_s{k}"
        r["l10", "replay", k] = f"e1_10_prog-s14x-10-s0_s{k}"             # the s0 program on both seeds
    r["goal", "default", 0] = "e1_goal_static_s0"
    r["goal", "opal", 0] = "e1_goal_opal_s0"                              # agent: Codex gpt-6-astra
    r["goal", "tuned", 0] = "e1_goal_lr8e-4_s0"
    return r


RUNS = _runs()
_cache = None


def episodes():
    global _cache
    if _cache is None:
        raw = json.loads(EPISODES.read_text())
        _cache = {name: {(t, i, s): v for t, i, s, v in eps} for name, eps in raw.items()}
    return _cache


def run(suite, arm, seed):
    """Per-episode successes {(task, init_state, seed): 0/1}; None if this arm was not run on this seed."""
    name = RUNS.get((suite, arm, seed))
    if name is None:
        return None
    return episodes()[name]  # KeyError here means the mapping names an evaluation that is not in the export


def seeds(suite, arm):
    return sorted(k for (s, a, k) in RUNS if s == suite and a == arm)


def rate(X):
    return 100.0 * sum(X.values()) / len(X)


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def sign_p(a, b):
    """Exact two-sided sign test on the discordant pairs."""
    n = a + b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


def pair(X, Y):
    """Episodes paired by (task, init_state, seed): n, successes of X, of Y, only-X, only-Y."""
    ks = [k for k in X if k in Y]
    if len(ks) != len(X) or len(ks) != len(Y):
        raise ValueError(f"runs do not share the same starts: {len(X)} vs {len(Y)}, common {len(ks)}")
    return (len(ks), sum(X[k] for k in ks), sum(Y[k] for k in ks),
            sum(1 for k in ks if X[k] and not Y[k]), sum(1 for k in ks if Y[k] and not X[k]))


def paired_ci(n, a, b, z=1.96):
    """Difference of paired proportions in points, with a normal-approximation 95% interval."""
    d = (a - b) / n
    se = math.sqrt(a + b - (a - b) ** 2 / n) / n
    return 100 * d, 100 * (d - z * se), 100 * (d + z * se)


T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}


def compare(pairs):
    """pairs: list of (X, Y). Episode-pooled paired difference X - Y, plus the run-level t interval."""
    per, tot = [], [0] * 5
    for X, Y in pairs:
        t = pair(X, Y)
        per.append(t)
        tot = [u + v for u, v in zip(tot, t)]
    n, kx, ky, a, b = tot
    d, lo, hi = paired_ci(n, a, b)
    diffs = [100 * (t[1] - t[2]) / t[0] for t in per]
    m = statistics.mean(diffs)
    if len(diffs) > 1:
        h = T95[len(diffs) - 1] * statistics.stdev(diffs) / math.sqrt(len(diffs))
    else:
        h = float("nan")
    return dict(runs=len(per), n=n, rate_x=100 * kx / n, rate_y=100 * ky / n, diff=d, lo=lo, hi=hi,
                only_x=a, only_y=b, p=sign_p(a, b), run_diffs=diffs, run_mean=m, run_lo=m - h, run_hi=m + h)


CURVES = FIG_DIR / "data" / "curves.json"  # exported by data/export_curves.py
_curves = None


def curves():
    global _curves
    if _curves is None:
        _curves = json.loads(CURVES.read_text())
    return _curves


def lr_curve(name):
    """(update, learning rate of the largest LoRA group) at every logged update (every 10 updates)."""
    return [(u, v) for u, v in curves()[name]["lr"] if v is not None]


def mean_lr(name):
    v = [x for _, x in lr_curve(name)]
    if len(v) < 590:
        raise ValueError(f"{name}: only {len(v)} logged learning rates")
    return sum(v) / len(v)


def val_curve(name):
    """(update, validation loss) records. Main-repository runs use 256 frames, the OPAL+Info code 2048:
    compare curves only within one code base."""
    return [(u, v) for u, v, *_ in curves()[name]["val"]]


def milestone(name, update):
    """(successes, episodes) of the evaluation at this update, or None (no such run or evaluation).
    u2000/u4000: 20 episodes per task; u6000: 50."""
    if name not in curves():
        return None
    m = curves()[name]["milestones"].get(str(update))
    return tuple(m) if m else None


def signed(x, nd=1):
    """+1.2 / −1.2 with a true minus sign."""
    s = f"{x:+.{nd}f}"
    return s.replace("-", "−")


def fmt_p(p):
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"
