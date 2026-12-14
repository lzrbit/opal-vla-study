# Figure (programs): how one OPAL agent rewrote its two programs during a run (Spatial seed 1), read left to right.
# (a) the fixed recipe that every run starts from; (b) the eight decisions, of 46, that changed a program, in order,
# each with the update from which it took effect, the file it changed and what it changed; (c) the programs at the end
# of the run, each changed line tagged with the decisions that wrote it. A decision has one colour in (b) and (c),
# from light (early) to dark (late).
# Data: data/agent_runs.json (program versions v000 ... v008, the 'applied' events). The program text is summarized
# line by line; every value and every change below is asserted against the program source.
#   python3 gen_fig8_programs.py  -> fig8_programs.pdf / .png
import json

from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from opal_data import FIG_DIR, episodes, rate
from paper_plot_style import ARMS, INK, INK2, panel_caption, plt, save_fig

RUN = "e1_spatial_opal_s1"
agent = json.load(open(FIG_DIR / "data" / "agent_runs.json"))[RUN]
P = agent["programs"]


def upd(v):
    return P[f"v{v:03d}"]["updater.py"]


def ana(v):
    return P[f"v{v:03d}"]["analysis.py"]


# ---- the eight changes, from the event log, and what each one changed in the program source ----
STEPS = sorted((e["k"], e["applied_at"], tuple(sorted(e["changed"])), e["version"]) for e in agent["events"]
               if e.get("kind") == "applied" and e.get("changed"))
assert [(k, u, f, v) for k, u, f, v in STEPS] == [
    (1, 50, ("analysis.py", "updater.py"), 1), (2, 100, ("analysis.py",), 2), (3, 150, ("updater.py",), 3),
    (6, 300, ("analysis.py",), 4), (8, 600, ("analysis.py",), 5), (15, 1600, ("updater.py",), 6),
    (17, 1850, ("updater.py",), 7), (20, 2250, ("updater.py",), 8)], STEPS
N_DEC = len(agent["decisions"])
assert N_DEC == 46 and agent["final_version"] == "v008"
for s in ('"initial_lr": 0.0001', '"betas": [0.9, 0.95]', '"eps": 1e-08', '"weight_decay": 0.01', "252 tensors",
          "8 tensors", "CLIP_GRAD_NORM = 1.0"):
    assert s in upd(0), s
assert "EVERY = 50" in ana(0) and "update-to-w" in ana(0)
for s in ("Own AdamW", '"lora_A": dict(lr=1.0e-4', '"lora_B": dict(lr=2.5e-4', '"head_w": dict(lr=1.0e-4',
          '"head_b": dict(lr=1.0e-4', "WARMUP = 300", "FLOOR = 0.1", "CLIP = 1.0"):
    assert s in upd(1), s                                                       # D1
assert "per-group statistics" in ana(1) and "Adam signal ratio" in ana(1) and "cos(grad, exp_avg)" in ana(1)
assert "EVERY = 10" in ana(2) and "REPORT_EVERY = 50" in ana(2) and "EVERY = 10" not in ana(1)       # D2
assert '"head_w": dict(lr=5.0e-5' in upd(3) and '"head_b": dict(lr=5.0e-5' in upd(3) and "warmup=150" in upd(3)  # D3
assert "1.15 * best" in ana(4) and "1.08 * min" in ana(4) and "wake" not in ana(3).split('"""')[2]   # D6
assert "noise_excess" in ana(5) and "noise_excess" not in ana(4)                                    # D8
assert '"head_b": dict(lr=1.0e-4' in upd(6) and '"head_w": dict(lr=5.0e-5' in upd(6)                # D15
assert "STEPS_LORA = ((1850, 0.5),)" in upd(7)                                                      # D17
for s in ("STEPS_LORA = ((1850, 0.5), (2250, 0.7))", "STEPS_HEAD = ((2250, 0.7),)"):                # D20
    assert s in upd(8), s
assert ana(8) == ana(5) and upd(8) == P[agent["final_version"]]["updater.py"]

# (b): what each decision changed; the file names come from the event log
WHAT = {1: ["own AdamW in four groups;", "LoRA B 2.5e-4, warmup 300;", "per-group statistics"],
        2: ["samples every 10 updates"],
        3: ["heads: peak 5e-5, warmup 150"],
        6: ["two wake-up rules"],
        8: ["a noise-floor estimate"],
        15: ["head biases back to 1e-4"],
        17: ["× 0.5 on both LoRA groups"],
        20: ["× 0.7 on every group"]}
FILES = {("analysis.py", "updater.py"): "updater.py + analysis.py", ("analysis.py",): "analysis.py",
         ("updater.py",): "updater.py"}

# (a) and (c): (key, lines, decisions that wrote them); one entry per row of the program
START = {"updater.py": [("Optimizer", ["AdamW, β = (0.9, 0.95),", "ε = 1e-8, weight decay 0.01"], []),
                        ("Groups", ["LoRA adapters (252 tensors);", "action and time heads (8)"], []),
                        ("Peak rate", ["1e-4 for both groups"], []),
                        ("Warmup", ["linear, to update 500"], []),
                        ("Decay", ["cosine, to 0.1 × peak at 6,000"], []),
                        ("Clipping", ["global gradient norm 1.0"], [])],
         "analysis.py": [("", ["every 50 updates: mean loss of recent", "windows, its slope and spread; per",
                               "parameter role: update-to-weight ratio,", "gradient–momentum cosine and norms"], [])]}
START_NOTE = ["Default keeps this program for all", "6,000 updates. Tuned is the same", "program with a peak rate of 8e-4."]
FINAL = {"updater.py": [("Optimizer", ["own AdamW, same β, ε, decay"], [1]),
                        ("Groups", ["LoRA A; LoRA B;", "head weights; head biases"], [1]),
                        ("Peak rate", ["LoRA A 1e-4; LoRA B 2.5e-4"], [1]),
                        ("", ["head weights 5e-5"], [3]),
                        ("", ["head biases 1e-4"], [3, 15]),
                        ("Warmup", ["LoRA to 300; heads to 150"], [1, 3]),
                        ("Decay", ["cosine, to 0.1 × peak at 6,000"], []),
                        ("", ["× 0.5 on LoRA from 1,850"], [17]),
                        ("", ["× 0.7 on all groups from 2,250"], [20]),
                        ("Clipping", ["global gradient norm 1.0"], [])],
         "analysis.py": [("", ["statistics per optimizer group,", "plus the Adam signal ratio"], [1]),
                         ("", ["sampled every 10 updates"], [2]),
                         ("", ["two wake-up rules"], [6]),
                         ("", ["a noise-floor estimate"], [8])]}
s_def, s_opal, s_tun = (rate(episodes()[n]) for n in ("e1_spatial_static_s1", RUN, "e1_spatial_lr8e-4_s1"))

# ---- colours: one per decision, light (early) to dark (late), in OPAL's hue ----
OPAL = ARMS["opal"]["color"]
RAMP = LinearSegmentedColormap.from_list("steps", ["#FAD3C5", OPAL, "#A3432A"])
KS = [k for k, *_ in STEPS]
COL = {k: RAMP(i / (len(KS) - 1)) for i, k in enumerate(KS)}


def on_colour(c):
    r, g, b = to_rgb(c)
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else INK


SLATE, MID, PANEL, BAND, RULE_C = "#3E4A59", "#6E7782", "#F1F3F5", "#E3E7EB", "#D3D8DD"
FS, FS_T, FS_S = 6.2, 6.6, 5.6
LH = 7.2                 # line height, pt
ROWGAP = 1.3             # extra space between rows
PAD = 4.4
TITLE = 14.0             # height of a panel's title band
HEAD = 10.5              # height of a file box's header band
KEYW = 34.0
CHIP_H = 7.4
W_PT = 6.5 * 72
X = {"a": (0.0, 146.0), "b": (160.0, 300.0), "c": (314.0, W_PT)}


def box_height(rows):
    return HEAD + PAD + sum(LH * len(lines) + ROWGAP for _, lines, _ in rows) - ROWGAP + PAD


def card_height(prog, note=()):
    return TITLE + PAD + sum(box_height(r) + PAD for r in prog.values()) + LH * len(note) + LH + 2 * PAD


H_PT = max(card_height(START, START_NOTE), card_height(FINAL)) + 2.0
CAP_PT = 15.0
fig = plt.figure(figsize=(6.5, (H_PT + CAP_PT) / 72))
ax = fig.add_axes([0, CAP_PT / (H_PT + CAP_PT), 1, H_PT / (H_PT + CAP_PT)])
ax.set_xlim(0, W_PT)
ax.set_ylim(0, H_PT)
ax.axis("off")


def rbox(x0, y0, x1, y1, fc, ec="none", lw=0.0, r=3.0, z=1):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def chip(x_right, y_top, k, z=5):
    """A decision tag 'Dk' in its colour, right-aligned at x_right, top at y_top; returns its left edge."""
    w = 3.4 + 3.25 * len(f"D{k}")
    rbox(x_right - w, y_top - CHIP_H, x_right, y_top, COL[k], r=1.8, z=z)
    ax.text(x_right - w / 2, y_top - CHIP_H / 2 - 0.1, f"D{k}", fontsize=FS_S, fontweight="bold", ha="center",
            va="center", color=on_colour(COL[k]), zorder=z + 1)
    return x_right - w


def panel(key, title, band):
    x0, x1 = X[key]
    rbox(x0, 0, x1, H_PT, PANEL, r=4.0, z=0)
    rbox(x0, H_PT - TITLE, x1, H_PT, band, r=4.0, z=0.5)
    ax.add_patch(Rectangle((x0, H_PT - TITLE), x1 - x0, TITLE / 2, fc=band, ec="none", zorder=0.6))
    ax.text(x0 + PAD + 1, H_PT - TITLE / 2, title, fontsize=FS_T, fontweight="bold", ha="left", va="center",
            color=INK, zorder=2)
    return x0, x1


def program_card(key, title, band, prog, footer, tags, note=()):
    x0, x1 = panel(key, title, band)
    y = H_PT - TITLE - PAD
    for fname, rows in prog.items():
        h = box_height(rows)
        bx0, bx1 = x0 + PAD, x1 - PAD
        rbox(bx0, y - h, bx1, y, "white", ec=RULE_C, lw=0.5, r=2.5, z=1)
        rbox(bx0, y - HEAD, bx1, y, BAND, r=2.5, z=1.1)
        ax.add_patch(Rectangle((bx0 + 0.25, y - HEAD), bx1 - bx0 - 0.5, HEAD / 2, fc=BAND, ec="none", zorder=1.2))
        ax.text(bx0 + 4, y - HEAD / 2, fname, fontsize=FS, fontweight="bold", ha="left", va="center", color=SLATE,
                zorder=2)
        ax.text(bx1 - 4, y - HEAD / 2, "optimizer" if fname == "updater.py" else "reports", fontsize=FS_S,
                ha="right", va="center", color=MID, zorder=2)
        yy = y - HEAD - PAD + 0.6
        for name, lines, ks in rows:
            top = yy
            vx = bx0 + 4 + (KEYW if any(n for n, _, _ in rows) else 0)
            if name:
                ax.text(bx0 + 4, yy, name, fontsize=FS, ha="left", va="top", color=INK2, zorder=2)
            ax.text(vx, yy, "\n".join(lines), fontsize=FS, ha="left", va="top", color=INK, linespacing=1.24,
                    zorder=2)
            yy -= LH * len(lines) + ROWGAP
            if tags and ks:
                xr = bx1 - 3.0
                for k in reversed(ks):
                    xr = chip(xr, top + 0.6, k) - 1.6
                ax.add_patch(Rectangle((bx0 + 1.0, yy + ROWGAP + 0.6), 1.6, top - yy - ROWGAP, fc=COL[ks[-1]],
                                       ec="none", zorder=3))
        y -= h + PAD
    if note:
        ax.text(x0 + PAD + 1, y - 0.5, "\n".join(note), fontsize=FS, color=MID, ha="left", va="top",
                linespacing=1.22, zorder=2)
    ax.text(x0 + PAD + 1, PAD, "Success: ", fontsize=FS, color=MID, ha="left", va="bottom", zorder=2)
    ax.text(x0 + PAD + 1 + 28.5, PAD, footer, fontsize=FS, fontweight="bold", color=INK, ha="left", va="bottom",
            zorder=2)


program_card("a", "Fixed recipe (Default)", BAND, START,
             f"Default {s_def:.1f}%,  Tuned {s_tun:.1f}%", tags=False, note=START_NOTE)
program_card("c", "Written by the OPAL agent", "#FBE3DA", FINAL, f"OPAL {s_opal:.1f}%", tags=True)

# ---- (b): the rewrites as a timeline that runs down the panel ----
x0, x1 = panel("b", f"{len(STEPS)} of {N_DEC} decisions changed a program", BAND)
SPINE = x0 + 11.0
TX = x0 + 21.0
heights = [LH * (1 + len(WHAT[k])) for k, *_ in STEPS]
top_y, bot_y = H_PT - TITLE - PAD - 1.0, PAD + LH + 4.0
gap = (top_y - bot_y - sum(heights)) / len(STEPS)
y = top_y
dots = []
for (k, u, files, _), h in zip(STEPS, heights):
    cy = y - LH / 2 - 0.3
    dots.append((k, cy))
    xl = chip(TX + 3.4 + 3.25 * len(f"D{k}"), y + 0.4, k)
    ax.text(xl + 3.4 + 3.25 * len(f"D{k}") + 3.0, cy, f"update {u:,}", fontsize=FS_S, fontweight="bold",
            color=INK, ha="left", va="center", zorder=2)
    ax.text(x1 - PAD, cy, FILES[files].replace(" + ", "\n+ ") if len(files) > 1 else FILES[files], fontsize=FS_S - 0.3,
            color=MID, ha="right", va="center", linespacing=1.0, zorder=2)
    ax.text(TX, y - LH - 0.2, "\n".join(WHAT[k]), fontsize=FS, color=INK, ha="left", va="top", linespacing=1.24,
            zorder=2)
    y -= h + gap
for (k, ya), (_, yb) in zip(dots, dots[1:]):
    ax.plot([SPINE, SPINE], [ya, yb], color=COL[k], lw=1.6, solid_capstyle="butt", zorder=2)
end_y = bot_y - 0.5
ax.plot([SPINE, SPINE], [dots[-1][1], end_y + 2.5], color=RULE_C, lw=1.6, ls=(0, (1.2, 1.4)), zorder=2)
for k, cy in dots:
    ax.add_patch(plt.Circle((SPINE, cy), 2.9, fc=COL[k], ec="white", lw=0.8, zorder=4))
ax.text(TX, end_y, f"decisions {KS[-1] + 1}–{N_DEC}: no change", fontsize=FS, color=MID, ha="left", va="center",
        zorder=2)

# ---- arrows between the panels ----
for xa, xb in ((X["a"][1], X["b"][0]), (X["b"][1], X["c"][0])):
    ax.add_patch(FancyArrowPatch((xa + 2.0, H_PT * 0.52), (xb - 1.5, H_PT * 0.52),
                                 arrowstyle="simple,head_length=5.0,head_width=7.0,tail_width=2.8", color="#98A1AB",
                                 lw=0, zorder=3))

caps = {"a": "The starting program", "b": "The agent's rewrites, in order", "c": "The programs after the run"}
for key, title in caps.items():
    x0, x1 = X[key]
    fig.text((x0 + x1) / 2 / W_PT, (CAP_PT - 4.0) / (H_PT + CAP_PT), r"$\mathbf{(" + key + r")}$" + " " + title,
             ha="center", va="top", fontsize=7.5, color=INK)
save_fig(fig, "fig8_programs")
