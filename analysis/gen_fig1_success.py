# Figure (results_success): closed-loop success of every arm on Spatial, Object and LIBERO-10, Nature style.
# A bar at the seed mean and one dot per training seed. In each suite, the arms that start from the default learning
# rate are on the left and the arms given the tuned magnitude on the right. Goal, where only Default, OPAL and Tuned
# were run, is left to the main table (gen_table2_main.py).
#   python3 gen_fig1_success.py  -> fig1_success.pdf / .png, fig1_data.csv (the table twin)
import csv
import statistics

import matplotlib.transforms as mtransforms

from opal_data import ARM_ORDER, DEV_RUNS, FIG_DIR, RUNS, SUITES, rate, run, seeds, wilson
from paper_plot_style import ARMS, INK, INK2, bar_handle, plt, save_fig, shade, style_axes, tint

STEP = 0.125           # distance between neighbouring bars
GAP = 0.09             # extra gap between the default-LR and the tuned-LR arms
BAR_W = 0.105
SLOT = {"default": -2.5, "opal": -1.5, "info": -0.5, "tuned": 0.5, "replay": 1.5, "b2": 2.5}
SEED_SPREAD = 0.034    # dots of one arm spread over this width
DOT = dict(marker="o", markersize=2.9, markerfacecolor="#262626", markeredgecolor="#FFFFFF",
           markeredgewidth=0.35, linestyle="none")


def xpos(c, arm):
    k = SLOT[arm]
    return c + k * STEP + (GAP / 2 if k > 0 else -GAP / 2)


fig, ax = plt.subplots(figsize=(6.5, 2.45))
fig.subplots_adjust(left=0.075, right=0.995, top=0.86, bottom=0.215)
style_axes(ax)
trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
SHOWN = [(s, n) for s, n in SUITES if s != "goal"]
rows = []
for i, (s, sname) in enumerate(SHOWN):
    c = float(i)
    for arm in ARM_ORDER:
        ks = seeds(s, arm)
        if not ks:
            continue
        vals = [rate(run(s, arm, k)) for k in ks]
        x0 = xpos(c, arm)
        col = ARMS[arm]["color"]
        m = statistics.mean(vals)
        ax.bar(x0, m, width=BAR_W, color=tint(col, 0.42), edgecolor=shade(col, 0.9), linewidth=0.7, zorder=2)
        n = len(ks)
        xs = [x0 + (j - (n - 1) / 2) * (SEED_SPREAD / max(n - 1, 1)) for j in range(n)] if n > 1 else [x0]
        ax.plot(xs, vals, zorder=3, **DOT)
        for k, x, v in zip(ks, xs, vals):
            if (s, arm, k) in DEV_RUNS:
                ax.text(x + 0.03, v, "†", fontsize=6.5, color=INK, ha="left", va="center", zorder=4)
            X = run(s, arm, k)
            lo, hi = wilson(sum(X.values()), len(X))
            rows.append(dict(suite=sname, arm=ARMS[arm]["label"], seed=k, evaluation=RUNS[s, arm, k],
                             successes=sum(X.values()), episodes=len(X), rate=f"{v:.1f}",
                             wilson_lo=f"{lo:.1f}", wilson_hi=f"{hi:.1f}"))
        print(f"{sname:10s} {ARMS[arm]['label']:24s} " + " ".join(f"s{k} {v:.1f}" for k, v in zip(ks, vals))
              + (f"  mean {m:.1f}" if n > 1 else ""))
    # group brackets under the axis: default learning rate | tuned magnitude
    for arms, lab in ((("default", "info"), "default LR"), (("tuned", "b2"), "tuned LR")):
        xa, xb = xpos(c, arms[0]) - BAR_W / 2, xpos(c, arms[1]) + BAR_W / 2
        ax.plot([xa, xb], [-0.045, -0.045], color=INK, lw=0.6, transform=trans, clip_on=False,
                solid_capstyle="butt")
        ax.text((xa + xb) / 2, -0.075, lab, transform=trans, ha="center", va="top", fontsize=6.5, color=INK2)
    ax.text(c, -0.2, sname, transform=trans, ha="center", va="top", fontsize=7.5, color=INK, fontweight="bold")

ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
ax.axhline(0, color=INK, lw=0.6, zorder=1)
ax.set_xlim(-0.5, len(SHOWN) - 0.5)
ax.set_ylim(0, 100)
ax.set_yticks(range(0, 101, 20))
ax.set_ylabel("Success rate (%)")
fig.legend(handles=[bar_handle(a) for a in ARM_ORDER], loc="upper center", bbox_to_anchor=(0.535, 1.0),
           ncol=6, handlelength=1.1, handleheight=0.9, handletextpad=0.45, columnspacing=1.5)
save_fig(fig, "fig1_success")

with open(FIG_DIR / "fig1_data.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"wrote fig1_data.csv ({len(rows)} runs)")
