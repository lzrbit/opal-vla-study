# Figure (rollouts): closed-loop episodes of Tuned and OPAL from the same initial state, one panel per task.
# The episodes are re-simulated: render_rollouts.py reruns the first evaluation batch of a task (initial states 0-24)
# with each run's final adapter and the seeds evaluate.py used, records the simulator state at every step, and
# renders the episodes in which Tuned succeeded and OPAL failed. GPU kernels are not deterministic, so a rerun can end
# differently from the recorded evaluation; each panel shows an episode whose rerun ends as recorded for both runs.
# Columns: steps 0, T/3, 2T/3 and T, where T is the step at which Tuned completed the task, and the last step of
# OPAL's episode (it ran until the step limit).
# Data: ../techreport/figures/sim/renders (picks.json, rollouts/*.json, frames/; written by export_frames.py)
#   python3 gen_fig9_rollouts.py  -> fig9_rollouts.pdf / .png, fig9_data.csv
# Needs Pillow; with PyMuPDF installed, the frames in the PDF are stored as JPEG (quality 90).
import csv
import os
import json
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle
from PIL import Image

from opal_data import FIG_DIR
from paper_plot_style import ARMS, INK, INK2, marker_kw, panel_caption, plt, save_fig

RENDERS = Path(os.environ.get("OPAL_RENDERS", FIG_DIR.parent / "techreport" / "figures" / "sim" / "renders"))
TASKS = [("l10:7", "LIBERO-10"), ("spatial:3", "Spatial"), ("goal:3", "Goal"), ("object:7", "Object")]
ARM_OF = {"lr8e-4": "tuned", "opal": "opal", "static": "default"}
FRACTIONS = (0, 1 / 3, 2 / 3, 1)
PX = 320                                    # tiles print at about 1.3 cm; 320 px is about 600 dpi

picks = json.loads((RENDERS / "picks.json").read_text())


def arm(run):
    return ARM_OF[run.split("_")[2]]


def summary(run, tid):
    return json.loads((RENDERS / "rollouts" / f"{run}_task{tid:02d}.json").read_text())


def frames(run, tid, init):
    d = RENDERS / "frames" / f"{run}_task{tid:02d}_init{init:02d}"
    return d, sorted(int(f.stem.split("_")[1]) for f in d.glob("agent_*.jpg"))


def tile(path):
    return np.asarray(Image.open(path).convert("RGB").resize((PX, PX), Image.LANCZOS))


def badge(ax, ok):
    """Check (success) or cross (failure) in a dark disc at the lower right of a tile."""
    x, y, r = 0.83, 0.17, 0.12
    ax.add_patch(Circle((x, y), r, transform=ax.transAxes, facecolor=ARMS["tuned"]["color"] if ok else "#B23A2B",
                        edgecolor="white", linewidth=0.6, zorder=5))
    if ok:
        ax.plot([x - 0.055, x - 0.015, x + 0.06], [y + 0.0, y - 0.045, y + 0.05], color="white", lw=0.9,
                transform=ax.transAxes, solid_capstyle="round", solid_joinstyle="round", zorder=6)
    else:
        for s in (1, -1):
            ax.plot([x - 0.045, x + 0.045], [y - 0.045 * s, y + 0.045 * s], color="white", lw=0.9,
                    transform=ax.transAxes, solid_capstyle="round", zorder=6)


rows, panels = [], []
for key, suite in TASKS:
    pk = picks.get(key)
    if not pk or not pk["inits"]:
        print(f"{key}: no episode rendered, panel skipped")
        continue
    tid = int(key.split(":")[1])
    tuned, opal = pk["runs"][0], pk["runs"][1]
    assert (arm(tuned), arm(opal)) == ("tuned", "opal"), pk["runs"]
    sums = {r: summary(r, tid) for r in pk["runs"]}
    for r, s in sums.items():
        rows.append(dict(task=key, suite=suite, instruction=s["task"], run=r, arm=arm(r), rerun_successes=sum(s["success"]),
                         eval_successes=sum(s["eval_success"]), same_outcome=s["match"], episodes=len(s["success"])))
    # an episode whose rerun ends as recorded for both runs: Tuned succeeded, OPAL failed
    good = [i for i in pk["inits"] if sums[tuned]["eval_success"][i] and not sums[opal]["eval_success"][i]]
    if not good:
        print(f"{key}: no rendered episode matches the recorded evaluation for both runs, panel skipped")
        continue
    init = good[0]
    T = sums[tuned]["steps"][init]
    assert sums[tuned]["success"][init] and not sums[opal]["success"][init]
    dt, kt = frames(tuned, tid, init)
    do, ko = frames(opal, tid, init)
    assert kt[-1] == T, (kt[-1], T)
    cols = [min(kt[:-1] or kt, key=lambda k: abs(k - f * T)) for f in FRACTIONS[:-1]] + [T]
    panels.append(dict(key=key, suite=suite, tid=tid, init=init, T=T, cols=cols, end=ko[-1],
                       instruction=sums[tuned]["task"], tuned=(dt, kt), opal=(do, ko)))

# ---- layout (inches): two panels per row; each panel = row labels + 5 columns of square tiles ----
W, GAP, LAB, S, G = 6.5, 0.22, 0.50, 0.5, 0.035
HEAD, CAP = 0.30, 0.30
n_rows = (len(panels) + 1) // 2
PH = HEAD + 2 * S + G                       # height of the tiles block with its header
H = n_rows * (PH + CAP) + 0.05
fig = plt.figure(figsize=(W, H))
pw = (W - GAP) / 2
for p_i, p in enumerate(panels):
    r, c = divmod(p_i, 2)
    x0 = c * (pw + GAP)
    y_top = H - r * (PH + CAP)
    axes = []
    for row, (name, (d, ks)) in enumerate((("tuned", p["tuned"]), ("opal", p["opal"]))):
        y = y_top - HEAD - (row + 1) * S - row * G
        lab = fig.add_axes([x0 / W, y / H, LAB / W, S / H])
        lab.set_axis_off()
        lab.plot([0.12], [0.5], **marker_kw(name, size=ARMS[name]["size"] + 0.6), clip_on=False)
        lab.text(0.30, 0.5, ARMS[name]["label"], va="center", ha="left", color=INK, fontsize=7)
        lab.set_xlim(0, 1)
        lab.set_ylim(0, 1)
        for j in range(5):
            ax = fig.add_axes([(x0 + LAB + j * (S + G)) / W, y / H, S / W, S / H])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            axes.append(ax)
            if j < 4:
                k = min(ks, key=lambda x: abs(x - p["cols"][j]))
            elif name == "opal":
                k = p["end"]
            else:                           # Tuned's episode ended at T
                ax.set_facecolor("#F1F3F5")
                ax.text(0.5, 0.5, f"done at\nstep {p['T']}", transform=ax.transAxes, ha="center", va="center",
                        color=INK2, fontsize=6.5, linespacing=1.3)
                continue
            ax.imshow(tile(d / f"agent_{k:04d}.jpg"), interpolation="none")
            if name == "tuned" and j == 3:
                badge(ax, True)
            if name == "opal" and j == 4:
                badge(ax, False)
    # header: the instruction, then the step of each column
    xc = lambda j: (x0 + LAB + j * (S + G) + S / 2) / W
    fig.text((x0 + LAB) / W, (y_top - 0.02) / H, f"“{p['instruction']}”", ha="left", va="top",
             fontsize=6.5, color=INK2, style="italic")
    for j in range(5):
        lbl = f"step {p['cols'][j]}" if j == 0 else (str(p["cols"][j]) if j < 4 else f"{p['end']} (limit)")
        fig.text(xc(j), (y_top - HEAD + 0.03) / H, lbl, ha="center", va="bottom", fontsize=6.5, color=INK)
    panel_caption(fig, axes, "abcd"[p_i], f"{p['suite']}, task {p['tid']}, initial state {p['init']}", gap=3)

save_fig(fig, "fig9_rollouts")
try:                                        # optional: store the frames as JPEG (4 MB -> under 1 MB, same look in print)
    import fitz                             # PyMuPDF; without it the PDF keeps the frames lossless
    pdf = FIG_DIR / "fig9_rollouts.pdf"
    doc = fitz.open(pdf)
    doc.rewrite_images(dpi_threshold=None, quality=90, lossy=True, lossless=True)
    doc.save(FIG_DIR / "fig9_rollouts.tmp.pdf", garbage=4, deflate=True)
    doc.close()
    (FIG_DIR / "fig9_rollouts.tmp.pdf").replace(pdf)
    print(f"frames stored as JPEG: {pdf.stat().st_size / 1e6:.1f} MB")
except ImportError:
    pass
with open(FIG_DIR / "fig9_data.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for p in panels:
    print(f"{p['suite']} task {p['tid']}: initial state {p['init']}, Tuned done at step {p['T']}, OPAL ran to "
          f"{p['end']}; columns {p['cols']}")
for r in rows:
    print(f"{r['run']:24s} task {r['task']:10s} rerun {r['rerun_successes']}/25, recorded {r['eval_successes']}/25, "
          f"same outcome {r['same_outcome']}/25")
