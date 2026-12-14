# Figure (replay), Nature style: scaling each OPAL+Info learning-rate program to the tuned magnitude (Scaled Replay, no agent) removes
# the gap to Tuned. Paired differences from the same-seed Tuned run, per run and pooled.
#   python3 gen_fig3_replay.py  -> fig3_replay.pdf / .png
import matplotlib.transforms as mtransforms

from opal_data import DEV_SEEDS, SUITE_NAME, compare, fmt_p, run, signed
from paper_plot_style import ARMS, INK, INK2, REF, RULE, legend_handle, marker_kw, plt, save_fig, style_axes

ROWS = [("spatial", 0), ("spatial", 1), ("spatial", 2), ("object", 0), ("l10", 0)]
OFF = 0.16
Y_POOL = -0.45


def row_label(s, k):
    return f"{SUITE_NAME[s]} s{k}" + ("†" if (s, k) in DEV_SEEDS else "")


def draw(ax, c, y, arm, pooled=False):
    col = ARMS[arm]["color"]
    if pooled:  # thin: t-interval over runs; thick: interval over pooled episodes
        ax.hlines(y, c["run_lo"], c["run_hi"], color=col, lw=0.8, zorder=2)
        ax.hlines(y, c["lo"], c["hi"], color=col, lw=2.8, zorder=2)
    else:
        ax.hlines(y, c["lo"], c["hi"], color=col, lw=1.0, zorder=2)
        for xe in (c["lo"], c["hi"]):  # small end caps, as in Nature forest plots
            ax.vlines(xe, y - 0.06, y + 0.06, color=col, lw=0.8, zorder=2)
    ax.plot([c["diff"]], [y], zorder=3, **marker_kw(arm))


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color="#AFAFAF", lw=0.6, shrinkA=3.5, shrinkB=3.5, mutation_scale=5))


fig, ax = plt.subplots(figsize=(4.6, 2.55))  # single-column report: wider than the old 3.45-in IEEE column
fig.subplots_adjust(left=0.18, right=0.80, top=0.88, bottom=0.17)
style_axes(ax, left=False)
trans_r = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
ys = list(range(len(ROWS), 0, -1))
for (s, k), y in zip(ROWS, ys):
    ci = compare([(run(s, "info", k), run(s, "tuned", k))])
    cr = compare([(run(s, "replay", k), run(s, "tuned", k))])
    arrow(ax, ci["diff"], y + OFF, cr["diff"], y - OFF)
    draw(ax, ci, y + OFF, "info")
    draw(ax, cr, y - OFF, "replay")
    ax.text(1.03, y, f"{signed(ci['diff'])} → {signed(cr['diff'])}", transform=trans_r, ha="left",
            va="center", fontsize=7.5, color=INK)
    print(f"{row_label(s, k):16s} OPAL+Info {signed(ci['diff'])} [{signed(ci['lo'])}, {signed(ci['hi'])}]  "
          f"Replay {signed(cr['diff'])} [{signed(cr['lo'])}, {signed(cr['hi'])}] p {fmt_p(cr['p'])}")

pi = compare([(run(s, "info", k), run(s, "tuned", k)) for s, k in ROWS])
pr = compare([(run(s, "replay", k), run(s, "tuned", k)) for s, k in ROWS])
arrow(ax, pi["diff"], Y_POOL + OFF, pr["diff"], Y_POOL - OFF)
draw(ax, pi, Y_POOL + OFF, "info", pooled=True)
draw(ax, pr, Y_POOL - OFF, "replay", pooled=True)
ax.text(1.03, Y_POOL, f"{signed(pi['diff'])} → {signed(pr['diff'])}", transform=trans_r, ha="left",
        va="center", fontsize=7.5, color=INK)
ax.text(1.03, len(ROWS) + 0.55, "Info → Replay", transform=trans_r, ha="left", va="bottom",
        fontsize=6.5, color=INK2)
for p, tag in ((pi, "OPAL+Info"), (pr, "Replay")):
    print(f"pooled {tag}: {signed(p['diff'])} [{signed(p['lo'])}, {signed(p['hi'])}], p {fmt_p(p['p'])}, "
          f"runs [{signed(p['run_lo'])}, {signed(p['run_hi'])}]")

ax.axhline(0.35, color=RULE, lw=0.6, zorder=0)
ax.axvline(0, color=REF, lw=0.7, ls=(0, (3, 2)), zorder=1)
ax.set_yticks(ys + [Y_POOL])
ax.set_yticklabels([row_label(s, k) for s, k in ROWS] + ["5 runs pooled"], color=INK)
ax.tick_params(axis="y", length=0)
ax.set_ylim(Y_POOL - 0.55, len(ROWS) + 0.55)
lo = min(pi["run_lo"], min(compare([(run(s, "info", k), run(s, "tuned", k))])["lo"] for s, k in ROWS))
ax.set_xlim(min(-25, lo - 1), 11)
ax.set_xticks([-20, -10, 0, 10])
ax.set_xlabel("Success minus same-seed Tuned (points)")
ax.legend(handles=[legend_handle("info"), legend_handle("replay")], loc="lower left", bbox_to_anchor=(0.0, 1.0),
          ncol=2, handletextpad=0.2, columnspacing=1.2, borderaxespad=0.2)
save_fig(fig, "fig3_replay")
