# Figure (agent_lr): every agent run's LoRA learning rate over training, as a multiple of Tuned's rate at the same
# update, with the decisions at which the agent changed its programs.
# Data: data/curves.json (learning rate of the largest LoRA group, every 10 updates) and data/agent_runs.json
# (OPAL's event log: the update at which each new program version took effect and which files it changed),
# both exported read-only from the server (data/export_curves.py, data/export_agent.py).
#   python3 gen_fig6_agent_lr.py  -> fig6_agent_lr.pdf / .png, fig6_data.csv
import csv
import json
import math

import numpy as np
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap

from opal_data import DEV_RUNS, FIG_DIR, RUNS, episodes, lr_curve, rate
from paper_plot_style import ARMS, INK, INK2, RULE, plt, save_fig

TUNED_REF = "e1_spatial_lr8e-4_s0"  # every Tuned run logs the same schedule (cosine, peak 8e-4)
SUITE_ORDER = [("spatial", "Spatial"), ("object", "Object"), ("l10", "LIBERO-10"), ("goal", "Goal")]
ARMS_SHOWN = ["opal", "info", "b2"]

agent = json.load(open(FIG_DIR / "data" / "agent_runs.json"))
tuned = dict(lr_curve(TUNED_REF))

rows = []  # (arm, suite, seed, run name)
for arm in ARMS_SHOWN:
    for skey, _ in SUITE_ORDER:
        for k in range(5):
            name = RUNS.get((skey, arm, k))
            if name:
                rows.append((arm, skey, k, name))


def program_changes(name):
    """(update, touches updater.py) for every new program version after the starting one."""
    out = []
    for e in agent[name]["events"]:
        if e.get("kind") == "applied" and e.get("changed"):
            out.append((e["applied_at"], "updater.py" in e["changed"]))
    return out


# 1/16 ... 2 of Tuned on a log2 scale, in half-octave bands centred on the labelled values, so that a rate within
# 16% of Tuned's keeps Tuned's colour. Light = far below Tuned, Tuned's blue = Tuned.
LO, HI = -4.25, 1.25
cmap = LinearSegmentedColormap.from_list("rel", [(0.0, "#F7F8FB"), (0.35, "#C9D3E6"), (0.8, ARMS["tuned"]["color"]),
                                                 (1.0, "#17213D")])
bounds = np.arange(LO, HI + 1e-9, 0.5)
cmap = LinearSegmentedColormap.from_list("rel", [(0.0, "#F7F8FB"), (0.35, "#C9D3E6"), (0.81, ARMS["tuned"]["color"]),
                                                 (1.0, "#17213D")])
norm = BoundaryNorm(bounds, cmap.N)

ROW_H, GAP_H = 1.0, 1.45  # row pitch and the space for each arm's heading
STRIP = (-0.02, 0.5)       # strip extent within a row (y grows downwards); program changes sit just above it
y, ys, heads = 0.0, [], []
for i, (arm, skey, k, name) in enumerate(rows):
    if i == 0 or rows[i - 1][0] != arm:
        heads.append((arm, y + 0.75))
        y += GAP_H
    ys.append(y)
    y += ROW_H
Y_END = y - 0.3

fig = plt.figure(figsize=(6.5, 0.55 + 0.142 * Y_END))
ax = fig.add_axes([0.205, 0.2, 0.66, 0.78])
cax = fig.add_axes([0.205, 0.07, 0.33, 0.02])
table = []
for (arm, skey, k, name), yy in zip(rows, ys):
    u = np.array([uu for uu, _ in lr_curve(name)])
    v = np.array([vv for _, vv in lr_curve(name)])
    t = np.array([tuned[uu] for uu in u])
    rel = np.log2(v / t)
    edges = np.concatenate([[0], (u[:-1] + u[1:]) / 2, [6000]])
    ax.pcolormesh(edges, [yy + STRIP[0], yy + STRIP[1]], rel[None, :], cmap=cmap, norm=norm, shading="flat",
                  rasterized=True)
    for uu, upd in program_changes(name):
        if upd:
            ax.plot([uu], [yy - 0.17], marker="v", markersize=3.0, color=INK, markeredgewidth=0, zorder=4)
        else:
            ax.plot([uu, uu], [yy - 0.3, yy - 0.06], color="#9A9A9A", lw=0.6, zorder=3)
    sname = dict(SUITE_ORDER)[skey]
    yc = yy + sum(STRIP) / 2
    ax.text(-90, yc, f"{sname} s{k}" + ("†" if (skey, arm, k) in DEV_RUNS else ""), ha="right",
            va="center", fontsize=6.5, color=INK)
    s = rate(episodes()[name])
    tn = RUNS.get((skey, "tuned", k))
    st = rate(episodes()[tn]) if tn else None
    ax.text(6290, yc, f"{s:.1f}", ha="right", va="center", fontsize=6.5, color=INK)
    if st is not None:  # Tuned was run on Spatial seeds 0-2 only; the cell stays empty for seeds 3 and 4
        ax.text(6800, yc, f"{st:.1f}", ha="right", va="center", fontsize=6.5, color=INK2)
    mean_rel = float(v.mean() / t.mean())  # as in the text: mean learning rate relative to Tuned's
    n_upd = sum(1 for _, upd in program_changes(name) if upd)
    n_ana = sum(1 for _, upd in program_changes(name) if not upd)
    table.append(dict(arm=ARMS[arm]["label"], suite=sname, seed=k, run=name, mean_lr_rel_tuned=f"{mean_rel:.3f}",
                      final_lr_rel_tuned=f"{v[-1] / t[-1]:.3f}", updater_changes=n_upd, analysis_only_changes=n_ana,
                      success=f"{s:.1f}", tuned_success="" if st is None else f"{st:.1f}"))
    print(f"{ARMS[arm]['label']:24s} {sname:9s} s{k}  mean LR/Tuned {mean_rel:.3f}  at u6000 {v[-1] / t[-1]:.3f}  "
          f"updater changes {n_upd:2d}  analysis-only {n_ana:2d}  success {s:.1f}  Tuned {st}")

for arm, yy in heads:
    ax.text(-1850, yy - 0.12, ARMS[arm]["label"], ha="left", va="bottom", fontsize=7, fontweight="bold",
            color=ARMS[arm]["color"] if arm != "opal" else "#D9704F")
    ax.plot([-1850, 6800], [yy, yy], color=RULE, lw=0.5, clip_on=False, zorder=0)
ax.text(6290, heads[0][1] - 0.12, "Success", ha="right", va="bottom", fontsize=6.5, color=INK)
ax.text(6800, heads[0][1] - 0.12, "Tuned", ha="right", va="bottom", fontsize=6.5, color=INK2)

ax.set_xlim(0, 6000)
ax.set_ylim(Y_END, heads[0][1] - 1.0)
ax.set_yticks([])
for side in ("left", "top", "right"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_linewidth(0.6)
ax.set_xticks([0, 1000, 2000, 3000, 4000, 5000, 6000])
ax.set_xticklabels(["0", "1k", "2k", "3k", "4k", "5k", "6k"])
ax.set_xlabel("Update")

cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                  ticks=[-4, -3, -2, -1, 0, 1])
cb.ax.set_xticklabels(["1/16", "1/8", "1/4", "1/2", "1", "2"])
cb.ax.tick_params(length=2.0, width=0.5, labelsize=6.5, pad=1.5)
cb.outline.set_linewidth(0.5)
cb.set_label("LoRA learning rate relative to Tuned at the same update", fontsize=6.5, labelpad=2)
kx, ky = 0.6, 0.072
fig.text(kx, ky + 0.016, "▼", fontsize=5.5, color=INK, ha="center", va="center")
fig.text(kx + 0.012, ky + 0.016, "new optimizer program (updater.py)", fontsize=6.5, ha="left", va="center")
fig.lines.append(plt.Line2D([kx, kx], [ky - 0.03, ky - 0.008], transform=fig.transFigure, color="#9A9A9A", lw=0.6))
fig.text(kx + 0.012, ky - 0.019, "new analysis program only (analysis.py)", fontsize=6.5, ha="left", va="center")
save_fig(fig, "fig6_agent_lr")

with open(FIG_DIR / "fig6_data.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)
