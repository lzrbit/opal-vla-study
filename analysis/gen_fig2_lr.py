# Figure (lr_magnitude), Nature style: (a) learning-rate trajectories of every arm on Spatial s1, the only seed with all six arms;
# (b) each run's mean learning rate relative to Tuned against its success minus the same-seed Tuned run.
# Learning rate = the largest LoRA group's, at every logged update (data/curves.json).
#   python3 gen_fig2_lr.py  -> fig2_lr.pdf / .png, fig2_data.csv (the table twin of panel b)
import csv

from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

from opal_data import FIG_DIR, episodes, lr_curve, mean_lr, rate, signed
from paper_plot_style import (ARMS, INK, INK2, REF, legend_handle, marker_kw, panel_caption, plt, save_fig,
                              style_axes)

TRAJ = [("default", "e1_spatial_static_s1"), ("opal", "e1_spatial_opal_s1"), ("info", "e1_spatial_opalp_s1_s4"),
        ("tuned", "e1_spatial_lr8e-4_s1"), ("replay", "e1_spatial_prog-s14x-spatial-s1_s1"),
        ("b2", "e1_spatial_opalp8x_s1_s4")]
TUNED = {("spatial", 0): "e1_spatial_lr8e-4_s0", ("spatial", 1): "e1_spatial_lr8e-4_s1",
         ("spatial", 2): "e1_spatial_lr8e-4_s2", ("object", 0): "e1_object_lr8e-4_s0",
         ("object", 1): "e1_object_lr8e-4_s1", ("object", 2): "e1_object_lr8e-4_s2",
         ("l10", 0): "e1_10_lr8e-4_s0", ("l10", 1): "e1_10_lr8e-4_s1", ("goal", 0): "e1_goal_lr8e-4_s0"}
# Fixed cosine schedules (peak 5e-5 ... 1.6e-3) with a same-seed Tuned run.
FIXED = ([("spatial", 0, f"e1_spatial_{a}_s0") for a in ("lr5e-5", "static", "static2x", "lr4e-4", "lr1.6e-3")]
         + [("spatial", k, f"e1_spatial_{a}_s{k}") for k in (1, 2) for a in ("static", "static2x", "lr4e-4")]
         + [("object", 0, "e1_object_static_s0"), ("l10", 0, "e1_10_static_s0"), ("goal", 0, "e1_goal_static_s0")])
AGENT = {
    "opal": [("spatial", k, f"e1_spatial_opal_s{k}") for k in range(3)]
            + [("spatial", 0, "e1_spatial_opal2x_s0"), ("spatial", 0, "e1_spatial_opal4x_s0"),  # started at 2e-4, 4e-4
               ("object", 0, "e1_object_opal_s0"), ("l10", 0, "e1_10_opal_s0"), ("goal", 0, "e1_goal_opal_s0")],
    "info": [("spatial", k, f"e1_spatial_opalp_s{k}_s4") for k in range(3)]
            + [("object", 0, "e1_object_opalp_s0_s4"), ("l10", 0, "e1_10_opalp_s0")],
    "replay": [("spatial", k, f"e1_spatial_prog-s14x-spatial-s{k}_s{k}") for k in range(3)]
              + [("object", k, f"e1_object_prog-s14x-object-s0_s{k}") for k in range(3)]
              + [("l10", k, f"e1_10_prog-s14x-10-s0_s{k}") for k in range(2)],
    "b2": [("object", k, f"e1_object_opalp8x_s{k}_s4") for k in range(3)]
          + [("spatial", 1, "e1_spatial_opalp8x_s1_s4"), ("l10", 0, "e1_10_opalp8x_s0_s4")],
}
DEV = {"e1_spatial_opalp_s0_s4", "e1_10_opalp_s0"}
DAGGER_LEFT = {"e1_10_opalp_s0"}  # an OPAL point sits just right of it
TUNED_PEAK = 8e-4


def point(suite, seed, name):
    t = TUNED[suite, seed]
    ratio = mean_lr(name) / mean_lr(t)
    s, st = rate(episodes()[name]), rate(episodes()[t])
    return dict(suite=suite, seed=seed, run=name, mean_lr=mean_lr(name), ratio=ratio, success=s, tuned_success=st,
                diff=s - st)


fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.5, 2.75), gridspec_kw=dict(width_ratios=[1, 1.1], wspace=0.3))
fig.subplots_adjust(left=0.075, right=0.995, top=0.79, bottom=0.16)

# (a) trajectories on Spatial s1
style_axes(axa)
for arm, name in TRAJ:
    u, v = zip(*lr_curve(name))
    axa.plot(u, v, color=ARMS[arm]["color"], lw=1.1, zorder=3 if arm in ("tuned", "default") else 2,
             solid_joinstyle="round")
axa.set_yscale("log")
axa.set_ylim(4e-6, 1.5e-3)  # warmup starts near zero; the first few updates leave the plot
axa.set_xlim(0, 6000)
axa.set_xticks([0, 2000, 4000, 6000])
axa.set_xticklabels(["0", "2k", "4k", "6k"])
axa.set_xlabel("Update")
axa.set_ylabel("LoRA learning rate")

# (b) mean learning rate vs success
style_axes(axb)
rows = []
for k in (0, 1, 2):  # the Spatial sweeps, joined per seed
    pts = sorted([point(s, sd, n) for s, sd, n in FIXED if s == "spatial" and sd == k] +
                 [point("spatial", k, TUNED["spatial", k])], key=lambda p: p["ratio"])
    axb.plot([p["ratio"] for p in pts], [p["diff"] for p in pts], color="#C8C8C8", lw=0.7, zorder=1)
for s, sd, n in FIXED:
    p = point(s, sd, n)
    rows.append(dict(p, group="fixed cosine"))
    axb.plot([p["ratio"]], [p["diff"]], zorder=2, **marker_kw("default", size=4.2))
# Tuned is (1, 0) by construction. A crosshair marks it instead of a marker, which would hide
# the Scaled Replay points that share x = 1.
axb.axvline(1.0, color=ARMS["tuned"]["color"], lw=0.8, ls=(0, (3, 2)), zorder=0)
axb.text(1.06, 9.0, "Tuned", fontsize=7, color=ARMS["tuned"]["color"], ha="left", va="center")
for arm in ("opal", "info", "replay", "b2"):
    for s, sd, n in AGENT[arm]:
        p = point(s, sd, n)
        rows.append(dict(p, group=ARMS[arm]["label"]))
        axb.plot([p["ratio"]], [p["diff"]], zorder=3, **marker_kw(arm))
        if n in DEV:
            left = n in DAGGER_LEFT
            axb.text(p["ratio"] / 1.07 if left else p["ratio"] * 1.07, p["diff"], "†", fontsize=6.5, color=INK,
                     ha="right" if left else "left", va="center")
axb.axhline(0, color=REF, lw=0.6, ls=(0, (3, 2)), zorder=0)
axb.set_xscale("log", base=2)
ticks = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2]
axb.xaxis.set_major_locator(FixedLocator(ticks))
axb.xaxis.set_minor_locator(NullLocator())
axb.set_xticklabels(["1/16", "1/8", "1/4", "1/2", "1", "2"])
axb.set_xlim(0.05, 2.6)
axb.set_ylim(-55, 12)
axb.set_xlabel("Mean learning rate relative to Tuned")
axb.set_ylabel("Success minus Tuned (points)")
top = axb.secondary_xaxis("top", functions=(lambda x: x * TUNED_PEAK, lambda x: x / TUNED_PEAK))
top.xaxis.set_major_locator(FixedLocator([t * TUNED_PEAK for t in ticks]))
top.xaxis.set_minor_locator(NullLocator())
top.set_xticklabels(["5e-5", "1e-4", "2e-4", "4e-4", "8e-4", "1.6e-3"])
top.tick_params(colors=INK, width=0.6, length=2.8, labelsize=6.5)
top.spines["top"].set_color(INK)
top.spines["top"].set_linewidth(0.6)
top.set_xlabel("Cosine peak with the same mean", fontsize=7, color=INK, labelpad=2.5)


fig.legend(handles=[legend_handle(a, line=True) for a in ("default", "opal", "info", "tuned", "replay", "b2")],
           loc="upper center", bbox_to_anchor=(0.535, 1.0), ncol=6, handletextpad=0.4, columnspacing=1.3,
           handlelength=2.0)
panel_caption(fig, axa, "a", "Learning rate during training, Spatial seed 1")
panel_caption(fig, axb, "b", "Mean learning rate and success, 40 runs")
save_fig(fig, "fig2_lr")

with open(FIG_DIR / "fig2_data.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["group", "suite", "seed", "run", "mean_lr", "ratio", "success",
                                      "tuned_success", "diff"])
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
for r in rows:
    print(f"{r['group']:24s} {r['run']:40s} ratio {r['ratio']:.3f}  diff {signed(r['diff'])}")
print(f"wrote fig2_data.csv ({len(rows)} runs)")
