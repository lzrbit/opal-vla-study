# Figure (signals), Nature style: mid-run evidence about the learning-rate magnitude, seed 0 of each suite.
# (a) validation loss of Default (cosine peak 1e-4) and Tuned (8e-4), same data order, main code base (256 frames);
# (b) success at u2000 and u4000 (20 episodes per task) and u6000 (50 per task) of Default, OPAL and Tuned, the arms
#     evaluated mid-run on all four suites.
#   python3 gen_fig4_signals.py  -> fig4_signals.pdf / .png, fig4_data.csv
import csv

from matplotlib.lines import Line2D

from opal_data import FIG_DIR, milestone, val_curve, wilson
from paper_plot_style import ARMS, INK, INK2, REF, legend_handle, marker_kw, panel_caption, plt, save_fig, style_axes

# (run-name key, key in opal_data, name)
SUITES4 = [("spatial", "spatial", "Spatial"), ("object", "object", "Object"), ("10", "l10", "LIBERO-10"),
           ("goal", "goal", "Goal")]
ARM_RUN = {"default": "e1_{s}_static_s0", "opal": "e1_{s}_opal_s0", "tuned": "e1_{s}_lr8e-4_s0"}
ARMS_B = ("default", "opal", "tuned")
DODGE = {"default": -250, "opal": 0, "tuned": 250}  # updates; markers of one update about 2.8 pt apart in print
X0 = 1000  # validation loss is drawn from this update on; earlier values are far above the plotted range


def interp(curve, u):
    for (u0, v0), (u1, v1) in zip(curve, curve[1:]):
        if u0 <= u <= u1:
            return v0 + (v1 - v0) * (u - u0) / (u1 - u0)


def below_for_good(d, t):
    """First update (10-update grid from X0) from which Tuned's interpolated validation loss stays below Default's."""
    grid = list(range(X0, 6001, 10))
    below = [interp(t, u) < interp(d, u) for u in grid]
    return next(u for i, u in enumerate(grid) if all(below[i:]))


def run_name(arm, s):
    return ARM_RUN[arm].format(s=s)


fig, axes = plt.subplots(2, 4, figsize=(6.5, 3.45), gridspec_kw=dict(hspace=0.78, wspace=0.42))
fig.subplots_adjust(left=0.08, right=0.995, top=0.838, bottom=0.116)
rows = []
for j, (s, skey, sname) in enumerate(SUITES4):
    ax = axes[0, j]
    style_axes(ax)
    curves = {arm: [(u, v) for u, v in val_curve(run_name(arm, s))] for arm in ("default", "tuned")}
    base = [v for u, v in curves["default"] if u >= X0]
    later = [v for arm in curves for u, v in curves[arm] if u >= X0]
    lo, hi = min(later) - 0.006, base[0] + 0.016
    for arm in ("default", "tuned"):
        u, v = zip(*curves[arm])
        ax.plot(u, v, color=ARMS[arm]["color"], lw=1.0, zorder=3 if arm == "tuned" else 2)
        for uu, vv in curves[arm]:
            rows.append(dict(panel="a", suite=sname, arm=ARMS[arm]["label"], update=uu, value=f"{vv:.4f}"))
            if uu >= X0 and vv > hi + 0.01:  # a spike above the plotted range: print its value at the top edge
                near_edge = uu < X0 + 250
                ax.text(uu, hi, f"{vv:.2f}", fontsize=6, color=INK2, ha="left" if near_edge else "center",
                        va="bottom")
    d, t = curves["default"], curves["tuned"]
    cu = below_for_good(d, t)  # from here on Tuned's loss stays below Default's
    ax.axvline(cu, color=REF, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.text(cu - 90, lo + 0.03 * (hi - lo), f"{cu:,}", fontsize=6, color=INK2, ha="right", va="bottom")
    print(f"{sname:10s} val loss: Tuned minus Default at u2000 {interp(t, 2000) - interp(d, 2000):+.4f}, "
          f"at u6000 {interp(t, 6000) - interp(d, 6000):+.4f}; Tuned below for good from u{below_for_good(d, t)}")
    ax.set_xlim(X0, 6000)
    ax.set_ylim(lo, hi)
    ax.set_xticks([2000, 4000, 6000])
    ax.set_xticklabels(["2k", "4k", "6k"])
    ax.set_title(f"{sname} s0", fontsize=7.5, color=INK, pad=9,
                 fontweight="bold")
    if j == 0:
        ax.set_ylabel("Validation loss")

    ax = axes[1, j]
    style_axes(ax)
    for arm in ARMS_B:
        name = run_name(arm, s)
        pts = [(u, milestone(name, u)) for u in (2000, 4000, 6000)]
        assert all(m for _, m in pts), (name, pts)
        xs = [u + DODGE[arm] for u, _ in pts]
        ys = [100 * k / n for _, (k, n) in pts]
        ci = [wilson(k, n) for _, (k, n) in pts]
        col = ARMS[arm]["color"]
        ax.plot(xs, ys, color=col, lw=0.9, zorder=2)
        ax.vlines(xs, [c[0] for c in ci], [c[1] for c in ci], color=col, lw=0.7, zorder=2)
        ax.plot(xs, ys, zorder=3, **marker_kw(arm, size=ARMS[arm]["size"] * 0.8))
        for (u, (k, n)), y, c in zip(pts, ys, ci):
            rows.append(dict(panel="b", suite=sname, arm=ARMS[arm]["label"], update=u, value=f"{y:.1f}",
                             successes=k, episodes=n, wilson_lo=f"{c[0]:.1f}", wilson_hi=f"{c[1]:.1f}"))
        print(f"{sname:10s} {ARMS[arm]['label']:10s} " + "  ".join(f"u{u}: {y:.1f} ({k}/{n})"
                                                             for (u, (k, n)), y in zip(pts, ys)))
    ax.set_xlim(1400, 6600)
    ax.set_xticks([2000, 4000, 6000])
    ax.set_xticklabels(["2k", "4k", "6k"])
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Update")
    if j == 0:
        ax.set_ylabel("Success rate (%)")

fig.legend(handles=[legend_handle(a, line=True) for a in ARMS_B], loc="upper center",
           bbox_to_anchor=(0.535, 1.0), ncol=3, handletextpad=0.4, columnspacing=1.6, handlelength=2.0)
panel_caption(fig, axes[0], "a", "Validation loss of Default and Tuned")
panel_caption(fig, axes[1], "b", "Success rate during and after training")
save_fig(fig, "fig4_signals")

with open(FIG_DIR / "fig4_data.csv", "w", newline="") as f:
    keys = ["panel", "suite", "arm", "update", "value", "successes", "episodes", "wilson_lo", "wilson_hi"]
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
print(f"wrote fig4_data.csv ({len(rows)} rows)")
