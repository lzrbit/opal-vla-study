# Figure (given_magnitude), Nature style: given the tuned magnitude, OPAL+Info stays close to Tuned but does not exceed it.
# (a) Scaled Replay and OPAL+Info (tuned start) minus the same-seed Tuned run; (b) tuned start minus Scaled Replay,
#     on the seeds where both were run (its own rows, so that no row is empty).
#   python3 gen_fig5_given_magnitude.py  -> fig5_given_magnitude.pdf / .png
from opal_data import DEV_SEEDS, SUITE_NAME, compare, fmt_p, run, signed
from paper_plot_style import (ARMS, INK, INK2, REF, RULE, SURFACE, legend_handle, marker_kw, panel_caption, plt,
                              save_fig, style_axes)

ROWS = [("spatial", 0), ("spatial", 1), ("spatial", 2), ("object", 0), ("object", 1), ("object", 2),
        ("l10", 0), ("l10", 1)]
OFF = 0.17
POOL_OFF = 0.25  # wider in the pooled row so the two value labels do not touch
Y_POOL = -0.5
DIFF_KW = dict(marker="o", markersize=4.0, markerfacecolor="#3A3A3A", markeredgecolor="#000000",
               markeredgewidth=0.5, linestyle="none")
DIFF_COLOR = "#3A3A3A"


def row_label(s, k):
    return f"{SUITE_NAME[s]} s{k}" + ("†" if (s, k) in DEV_SEEDS else "")


def draw(ax, c, y, color, kw, pooled=False, cap=0.07):
    if pooled:  # thin: t-interval over runs; thick: interval over pooled episodes
        ax.hlines(y, c["run_lo"], c["run_hi"], color=color, lw=0.8, zorder=2)
        ax.hlines(y, c["lo"], c["hi"], color=color, lw=2.8, zorder=2)
        ax.text(max(c["run_hi"], c["hi"]) + 0.5, y, f"{signed(c['diff'])} [{signed(c['lo'])}, {signed(c['hi'])}]",
                ha="left", va="center", fontsize=6.5, color=INK2)
    else:
        ax.hlines(y, c["lo"], c["hi"], color=color, lw=1.0, zorder=2)
        for xe in (c["lo"], c["hi"]):  # small end caps, as in Nature forest plots
            ax.vlines(xe, y - cap, y + cap, color=color, lw=0.8, zorder=2)
    ax.plot([c["diff"]], [y], zorder=3, **kw)


def show(tag, c):
    extra = f", runs [{signed(c['run_lo'])}, {signed(c['run_hi'])}]" if c["runs"] > 1 else ""
    print(f"{tag:42s} {signed(c['diff'])} [{signed(c['lo'])}, {signed(c['hi'])}] p {fmt_p(c['p'])}{extra}")


ROWS_B = [(s, k) for s, k in ROWS if run(s, "b2", k) is not None and run(s, "replay", k) is not None]
fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.5, 2.75),
                               gridspec_kw=dict(width_ratios=[1.75, 1], wspace=0.36))
fig.subplots_adjust(left=0.115, right=0.99, top=0.88, bottom=0.16)  # saved PDF is about 7.0 in wide
for ax, rows in ((axa, ROWS), (axb, ROWS_B)):
    style_axes(ax, left=False)
    ax.axvline(0, color=REF, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.axhline(0.35, color=RULE, lw=0.6, zorder=0)
    n = len(rows)
    for i in range(n - 1):  # between suites
        if rows[i][0] != rows[i + 1][0]:
            ax.axhline(n - i - 0.5, color=RULE, lw=0.4, zorder=0)
    ax.set_ylim(Y_POOL - 0.6, n + 0.55)
    ax.tick_params(axis="y", length=0)

ys = list(range(len(ROWS), 0, -1))
ys_b = dict(zip(ROWS_B, range(len(ROWS_B), 0, -1)))
CAP_B = 0.07 * (len(ROWS_B) + 1.15) / (len(ROWS) + 1.15)  # caps of the same printed height in both panels
pooled_a = {"replay": [], "b2": []}
pooled_b = []
for (s, k), y in zip(ROWS, ys):
    for arm, dy in (("replay", OFF), ("b2", -OFF)):
        if run(s, arm, k) is None:
            continue
        prs = [(run(s, arm, k), run(s, "tuned", k))]
        pooled_a[arm] += prs
        c = compare(prs)
        draw(axa, c, y + dy, ARMS[arm]["color"], marker_kw(arm))
        show(f"(a) {row_label(s, k)} {ARMS[arm]['label']}", c)
    if run(s, "b2", k) is not None and run(s, "replay", k) is not None:
        prs = [(run(s, "b2", k), run(s, "replay", k))]
        pooled_b += prs
        c = compare(prs)
        draw(axb, c, ys_b[s, k], DIFF_COLOR, DIFF_KW, cap=CAP_B)
        show(f"(b) {row_label(s, k)} tuned start - replay", c)

for arm, dy in (("replay", POOL_OFF), ("b2", -POOL_OFF)):
    c = compare(pooled_a[arm])
    draw(axa, c, Y_POOL + dy, ARMS[arm]["color"], marker_kw(arm), pooled=True)
    show(f"(a) pooled {ARMS[arm]['label']} ({c['runs']} runs)", c)
c = compare(pooled_b)
draw(axb, c, Y_POOL, DIFF_COLOR, DIFF_KW, pooled=True)
show(f"(b) pooled tuned start - replay ({c['runs']} pairs)", c)

axa.set_yticks(ys + [Y_POOL])
axa.set_yticklabels([row_label(s, k) for s, k in ROWS] + ["Pooled"], color=INK)
axb.set_yticks(list(ys_b.values()) + [Y_POOL])
axb.set_yticklabels([row_label(s, k) for s, k in ys_b] + ["Pooled"], color=INK)
axa.set_xlim(-14, 13)
axa.set_xticks([-10, -5, 0, 5, 10])
axb.set_xlim(-7.5, 8.5)
axb.set_xticks([-5, 0, 5])
axa.set_xlabel("Success minus same-seed Tuned (points)")
axb.set_xlabel("Tuned start minus Scaled Replay (points)")
axa.legend(handles=[legend_handle("replay"), legend_handle("b2")], loc="lower right", bbox_to_anchor=(1.0, 1.0),
           ncol=2, handletextpad=0.2, columnspacing=1.2, borderaxespad=0.2)
panel_caption(fig, axa, "a", "Scaled Replay and tuned start against Tuned")
panel_caption(fig, axb, "b", "Online control against a fixed program")
save_fig(fig, "fig5_given_magnitude")
