# Figure (decisions): one OPAL run, Spatial seed 1, decision by decision. (a) Validation loss of the run, of Default
# and of Tuned, with the agent's program changes and its stated reasons; (b) the learning rate of the run's two LoRA
# groups against Default's and Tuned's; (c) closed-loop success of the three runs at update 6,000.
# Data: data/curves.json, data/agent_runs.json (the agent's replies, program versions and event log) and
# data/u6000_episodes.json. The quotations are the agent's own words, shortened with an ellipsis where marked.
#   python3 gen_fig7_decisions.py  -> fig7_decisions.pdf / .png
import json

import numpy as np

from opal_data import FIG_DIR, episodes, lr_curve, rate, val_curve, wilson
from paper_plot_style import (ARMS, INK, INK2, REF, legend_handle, panel_caption, plt, save_fig, shade,
                              style_axes)

RUN, DEFAULT, TUNED = "e1_spatial_opal_s1", "e1_spatial_static_s1", "e1_spatial_lr8e-4_s1"
OPAL_DARK = shade(ARMS["opal"]["color"], 0.8)
agent = json.load(open(FIG_DIR / "data" / "agent_runs.json"))[RUN]
changes = [(e["k"], e["applied_at"], "updater.py" in e["changed"]) for e in agent["events"]
           if e.get("kind") == "applied" and e.get("changed")]
decision_points = sorted(int(d["requested_at"]) for d in agent["decisions"].values())

# (decision, update, the agent's reason in its own words, what it changed); checked against data/agent_runs.json
CARDS = [
    (1, 50, "Gradients on the LoRA weights point the same way update after update … That suggests the rate is too low",
     "LoRA B peak 1e-4 → 2.5e-4; warmup to update 300"),
    (3, 150, "the heads have settled and their remaining updates are mostly noise",
     "peak rate of the action and time heads 1e-4 → 5e-5"),
    (17, 1850, "validation stopped improving and that was my condition for decaying earlier",
     "both LoRA groups × 0.5"),
    (20, 2250, "Halving the LoRA rate helped validation more than I predicted",
     "every group × 0.7"),
]
for k, u, quote, _ in CARDS:  # every quotation must appear verbatim (up to the ellipsis) in the agent's reply
    text = " ".join(agent["decisions"][f"{k:03d}"]["text"].split())
    for part in quote.split(" … "):
        assert part in text, (k, part)
    assert (k, u, True) in changes, (k, u)

fig = plt.figure(figsize=(6.5, 4.75))
L, R = 0.085, 0.99
gs = fig.add_gridspec(2, 2, width_ratios=[5.2, 1.3], height_ratios=[1.3, 1], hspace=0.42, wspace=0.3,
                      left=L, right=R, top=0.74, bottom=0.1)
axa, axb, axc = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
pa = axa.get_position()


def fx(u):  # update -> figure x
    return pa.x0 + pa.width * u / 6000


# (a) validation loss
YLO, YHI = 0.195, 0.335
style_axes(axa)
for arm, name in (("default", DEFAULT), ("tuned", TUNED), ("opal", RUN)):
    u, v = zip(*val_curve(name))
    axa.plot(u, v, color=ARMS[arm]["color"], lw=1.2 if arm == "opal" else 1.0, zorder=3 if arm == "opal" else 2)
for x in decision_points:  # all 46 decision points
    axa.plot([x, x], [YHI - 0.0045, YHI], color="#A8A8A8", lw=0.5, zorder=1)
TRI_Y = pa.y1 + 0.012
for k, u, upd in changes:
    for ax in (axa, axb):
        ax.axvline(u, color=OPAL_DARK if upd else "#B8B8B8", lw=0.6, ls=(0, (1.5, 1.5)), zorder=1)
    if upd:
        fig.text(fx(u), TRI_Y, "▼", fontsize=5.5, ha="center", va="center", color=INK)
        dx = {1: -0.004, 3: 0.004, 15: -0.002, 17: 0.002}.get(k, 0)
        ha = {1: "right", 3: "left", 15: "right", 17: "left"}.get(k, "center")
        fig.text(fx(u) + dx, TRI_Y + 0.017, f"D{k}", fontsize=6.3, ha=ha, va="center", color=INK)

# decision cards above the panel, left to right in decision order, each tied to its marker
CARD_W, CARD_TOP = 0.215, 0.985
lefts = [L + i * ((R - L - CARD_W) / 3) for i in range(4)]
for (k, u, quote, action), x0 in zip(CARDS, lefts):
    import textwrap

    lines = textwrap.wrap(f"“{quote}”", 31)
    acts = textwrap.wrap("→ " + action, 31)
    y = CARD_TOP
    fig.text(x0 + 0.008, y, f"Decision {k} · update {u:,}", fontsize=6.3, fontweight="bold", color=OPAL_DARK,
             ha="left", va="top")
    y -= 0.028
    fig.text(x0 + 0.008, y, "\n".join(lines), fontsize=6.3, color=INK, ha="left", va="top", linespacing=1.18)
    y -= 0.0205 * len(lines) + 0.004
    fig.text(x0 + 0.008, y, "\n".join(acts), fontsize=6.3, color=INK2, ha="left", va="top", linespacing=1.18)
    y_end = y - 0.0205 * len(acts)
    fig.lines.append(plt.Line2D([x0 + 0.002, x0 + 0.002], [CARD_TOP + 0.002, y_end + 0.008],
                                transform=fig.transFigure, color=OPAL_DARK, lw=1.0))
    card_bottom = 0.8
    fig.lines.append(plt.Line2D([x0 + 0.002, x0 + 0.002, fx(u)], [y_end + 0.008, card_bottom, TRI_Y + 0.03],
                                transform=fig.transFigure, color="#9A9A9A", lw=0.5))

axa.set_xlim(0, 6000)
axa.set_ylim(YLO, YHI)
axa.set_yticks([0.20, 0.24, 0.28, 0.32])
axa.set_xticks([0, 1000, 2000, 3000, 4000, 5000, 6000])
axa.set_xticklabels([])
axa.set_ylabel("Validation loss")
axa.legend(handles=[plt.Line2D([], [], color=ARMS[a]["color"], lw=1.2, label=ARMS[a]["label"])
                    for a in ("default", "opal", "tuned")], loc="upper right", bbox_to_anchor=(1.0, 0.93), ncol=3,
           handlelength=1.8)

# (b) learning rates
style_axes(axb)
for arm, name in (("tuned", TUNED), ("default", DEFAULT)):
    u, v = zip(*lr_curve(name))
    axb.plot(u, v, color=ARMS[arm]["color"], lw=1.0)
lg = agent["lr_groups"]
ends = {}
for g, ls in (("lora_B", "-"), ("lora_A", (0, (3, 1.5)))):
    uu, vv = zip(*[(u, d[g] if g in d else d["expert_lora"]) for u, d in lg])
    axb.plot(uu, vv, color=OPAL_DARK if g == "lora_B" else ARMS["opal"]["color"], lw=1.2, ls=ls, zorder=3)
    ends[g] = vv[-1]
labels = [("Tuned", lr_curve(TUNED)[-1][1], ARMS["tuned"]["color"]),
          ("Default", lr_curve(DEFAULT)[-1][1] * 1.5, shade(ARMS["default"]["color"], 0.85)),
          ("OPAL, LoRA B", ends["lora_B"] * 0.68, OPAL_DARK),
          ("OPAL, LoRA A", ends["lora_A"] * 0.78, ARMS["opal"]["color"])]
for lab, yv, col in labels:
    axb.text(6070, yv, lab, fontsize=6.3, va="center", ha="left", color=col)
axb.set_yscale("log")
axb.set_ylim(2e-6, 1.5e-3)
axb.set_xlim(0, 6000)
axb.set_xticks([0, 1000, 2000, 3000, 4000, 5000, 6000])
axb.set_xticklabels(["0", "1k", "2k", "3k", "4k", "5k", "6k"])
axb.set_xlabel("Update")
axb.set_ylabel("Learning rate")

# (c) success at update 6,000
style_axes(axc)
for i, (arm, name) in enumerate((("default", DEFAULT), ("opal", RUN), ("tuned", TUNED))):
    eps = episodes()[name]
    k, n = sum(eps.values()), len(eps)
    lo, hi = wilson(k, n)
    s = rate(eps)
    c = ARMS[arm]["color"]
    axc.bar(i, s, width=0.62, color=c if arm != "default" else "#C8C8C8", edgecolor=shade(c, 0.75), lw=0.5)
    axc.plot([i, i], [lo, hi], color=INK, lw=0.7)
    axc.text(i, hi + 2, f"{s:.1f}", ha="center", va="bottom", fontsize=6.3)
    print(f"{ARMS[arm]['label']:8s} success {s:.1f} ({k}/{n}), validation loss at u6000 {val_curve(name)[-1][1]:.4f}")
axc.set_xticks([0, 1, 2])
axc.set_xticklabels(["Default", "OPAL", "Tuned"], fontsize=6.3)
axc.tick_params(axis="x", length=0)
axc.set_ylim(0, 100)
axc.set_yticks([0, 25, 50, 75, 100])
axc.set_ylabel("Success rate (%)")
axc.set_xlim(-0.55, 2.55)

panel_caption(fig, axa, "a", "Validation loss and the agent's program changes")
panel_caption(fig, axb, "b", "Learning rates of the two LoRA groups")
panel_caption(fig, axc, "c", "Final success")
save_fig(fig, "fig7_decisions")
