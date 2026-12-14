# Shared style for the paper figures: Nature-journal look (2026-12-14; the earlier style is in ../figures_v1_backup).
# Typeface: Arial for every label. Text 7 pt, panel letters 8.5-pt bold lowercase (a, b, ...), black 0.6-pt axes with
# outward ticks, no grid, legends without frames.
# Arm colours come from the Nature Publishing Group (NPG) palette: #E64B35, #F39B7F, #3C5488, #4DBBD5 and #00A087,
# the last darkened to #008C75 so that it stays apart from the cyan under colour-vision deficiency. Default is a
# neutral gray. Checked with a Machado-2009 simulation (OKLab dE x 100): every pair of arms that sit next to each
# other in a figure is at least 10 apart for protan, deutan and tritan viewers; Default and the green are close
# for deutan viewers, so Default is always drawn hollow and every arm keeps its own marker shape.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from opal_data import FIG_DIR  # noqa: E402

INK = "#1A1A1A"       # text, axes, ticks
INK2 = "#555555"      # secondary text (annotations, value labels)
AXIS = "#1A1A1A"      # axis lines are black in Nature figures
REF = "#8C8C8C"       # reference lines (zero, Tuned crosshair), dashed
RULE = "#D9D9D9"      # separators between row groups
GRID = RULE           # kept for older scripts
SURFACE = "#FFFFFF"


def mix(c, other, f):
    """Blend: f of colour c and 1 - f of other."""
    a, b = to_rgb(c), to_rgb(other)
    return to_hex(tuple(f * x + (1 - f) * y for x, y in zip(a, b)))


def tint(c, f=0.35):
    return mix(c, "#FFFFFF", f)


def shade(c, f=0.7):
    return mix(c, "#000000", f)


ARMS = {
    "default": dict(label="Default", color="#8C8C8C", marker="o", size=4.0, hollow=True),
    "opal": dict(label="OPAL", color="#F39B7F", marker="^", size=4.6),
    "info": dict(label="OPAL+Info", color="#E64B35", marker="v", size=4.6),
    "tuned": dict(label="Tuned", color="#3C5488", marker="s", size=3.8),
    "replay": dict(label="Scaled Replay", color="#4DBBD5", marker="D", size=3.6),
    "b2": dict(label="OPAL+Info (tuned start)", color="#008C75", marker="p", size=4.6),
}

FONT_SIZE = 7
PANEL_SIZE = 8.5
matplotlib.rcParams.update({
    "font.size": FONT_SIZE,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "axes.labelsize": FONT_SIZE,
    "axes.titlesize": FONT_SIZE,
    "axes.titleweight": "normal",
    "axes.linewidth": 0.6,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK,
    "axes.labelpad": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.unicode_minus": True,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.size": 1.6,
    "ytick.minor.size": 1.6,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "lines.linewidth": 1.0,
    "lines.solid_capstyle": "round",
    "legend.fontsize": FONT_SIZE,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.4,
    "legend.columnspacing": 1.3,
    "legend.borderaxespad": 0.0,
    "text.color": INK,
    "pdf.fonttype": 42,   # embed TrueType Arial, not Type 3
    "ps.fonttype": 42,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def marker_kw(arm, size=None):
    s = ARMS[arm]
    if s.get("hollow"):
        return dict(marker=s["marker"], markersize=size or s["size"], markerfacecolor=SURFACE,
                    markeredgecolor=shade(s["color"], 0.85), markeredgewidth=0.9, linestyle="none")
    # a darker rim of the same hue keeps light colours (apricot, cyan) visible on white
    return dict(marker=s["marker"], markersize=size or s["size"], markerfacecolor=s["color"],
                markeredgecolor=shade(s["color"], 0.62), markeredgewidth=0.5, linestyle="none")


def legend_handle(arm, line=False):
    kw = marker_kw(arm)
    if line:
        kw = {k: v for k, v in kw.items() if k != "linestyle"}
        return Line2D([], [], color=ARMS[arm]["color"], lw=1.0, label=ARMS[arm]["label"], **kw)
    return Line2D([], [], label=ARMS[arm]["label"], **kw)


def bar_handle(arm):
    c = ARMS[arm]["color"]
    return Patch(facecolor=tint(c, 0.45), edgecolor=c, linewidth=0.8, label=ARMS[arm]["label"])


def style_axes(ax, grid_axis=None, left=True):
    """Nature look: left and bottom spines only, black, outward ticks, no grid (grid_axis is ignored)."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    if not left:
        ax.spines["left"].set_visible(False)
    ax.grid(False)
    ax.set_axisbelow(True)


def panel_label(ax, letter, x=-0.12, y=1.02, **kw):
    """Bold lowercase panel letter at the top left, in axes coordinates."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=PANEL_SIZE, fontweight="bold", color=INK,
            ha="left", va="bottom", **kw)


def panel_caption(fig, axes, letter, title="", gap=4.5, size=FONT_SIZE + 0.5):
    """Panel letter and title, '(a) title', centred under one panel or under a row of panels, below their tick
    labels and axis labels. Call once the layout is final: it measures the drawn axes."""
    import numpy as np

    axes = list(np.atleast_1d(axes).ravel())
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    bottom = min(to_fig.transform((0, ax.get_tightbbox(renderer).y0))[1] for ax in axes)
    x0 = min(ax.get_position().x0 for ax in axes)
    x1 = max(ax.get_position().x1 for ax in axes)
    text = r"$\mathbf{(" + letter + r")}$" + ("\u2002" + title if title else "")
    return fig.text((x0 + x1) / 2, bottom - gap / 72 / fig.get_figheight(), text, ha="center", va="top",
                    fontsize=size, color=INK)


def save_fig(fig, name):
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"saved {name}.pdf / {name}.png")
