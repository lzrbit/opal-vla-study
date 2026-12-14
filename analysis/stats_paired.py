# Every paired comparison drawn in Figures 3 and 5, written to stats_paired.csv (the table twin of the figures).
#   python3 stats_paired.py
import csv

from opal_data import FIG_DIR, SUITE_NAME, compare, fmt_p, run, signed

ROWS_FIG3 = [("spatial", 0), ("spatial", 1), ("spatial", 2), ("object", 0), ("l10", 0)]
ROWS_FIG5 = [("spatial", 0), ("spatial", 1), ("spatial", 2), ("object", 0), ("object", 1), ("object", 2),
             ("l10", 0), ("l10", 1)]


def label(suite, seed):
    return f"{SUITE_NAME[suite]} s{seed}"


def comparisons():
    """(figure, group, row label, arm x, arm y, [(X, Y), ...]) for every comparison the figures draw."""
    out = []
    for s, k in ROWS_FIG3:
        out.append(("fig3", "run", label(s, k), "info", "tuned", [(run(s, "info", k), run(s, "tuned", k))]))
        out.append(("fig3", "run", label(s, k), "replay", "tuned", [(run(s, "replay", k), run(s, "tuned", k))]))
    for arm in ("info", "replay"):
        out.append(("fig3", "pooled", "5 runs pooled", arm, "tuned",
                    [(run(s, arm, k), run(s, "tuned", k)) for s, k in ROWS_FIG3]))
    out.append(("fig3", "pooled", "5 runs pooled", "replay", "info",
                [(run(s, "replay", k), run(s, "info", k)) for s, k in ROWS_FIG3]))
    for arm in ("replay", "b2"):
        have = [(s, k) for s, k in ROWS_FIG5 if run(s, arm, k) is not None]
        for s, k in have:
            out.append(("fig5a", "run", label(s, k), arm, "tuned", [(run(s, arm, k), run(s, "tuned", k))]))
        out.append(("fig5a", "pooled", f"{len(have)} runs pooled", arm, "tuned",
                    [(run(s, arm, k), run(s, "tuned", k)) for s, k in have]))
        obj = [(s, k) for s, k in have if s == "object"]
        out.append(("fig5a", "pooled", "Object 3 seeds pooled", arm, "tuned",
                    [(run(s, arm, k), run(s, "tuned", k)) for s, k in obj]))
        if arm == "b2":
            noL = [(s, k) for s, k in have if s != "l10"]
            out.append(("fig5a", "pooled", "without LIBERO-10", arm, "tuned",
                        [(run(s, arm, k), run(s, "tuned", k)) for s, k in noL]))
    both = [(s, k) for s, k in ROWS_FIG5 if run(s, "b2", k) is not None and run(s, "replay", k) is not None]
    for s, k in both:
        out.append(("fig5b", "run", label(s, k), "b2", "replay", [(run(s, "b2", k), run(s, "replay", k))]))
    out.append(("fig5b", "pooled", f"{len(both)} pairs pooled", "b2", "replay",
                [(run(s, "b2", k), run(s, "replay", k)) for s, k in both]))
    obj = [(s, k) for s, k in both if s == "object"]
    out.append(("fig5b", "pooled", "Object 3 seeds pooled", "b2", "replay",
                [(run(s, "b2", k), run(s, "replay", k)) for s, k in obj]))
    return out


def table():
    """Unrounded values; round only when displaying (rounding twice shifts some interval ends by 0.1)."""
    rows = []
    for fig, group, lab, ax, ay, prs in comparisons():
        c = compare(prs)
        rows.append(dict(figure=fig, group=group, row=lab, arm=ax, versus=ay, runs=c["runs"], episodes=c["n"],
                         rate_arm=c["rate_x"], rate_versus=c["rate_y"], diff=c["diff"], ci_lo=c["lo"], ci_hi=c["hi"],
                         only_arm=c["only_x"], only_versus=c["only_y"], sign_test_p=c["p"],
                         run_diffs=" ".join(f"{d:+.1f}" for d in c["run_diffs"]),
                         run_t_lo=c["run_lo"] if c["runs"] > 1 else "",
                         run_t_hi=c["run_hi"] if c["runs"] > 1 else ""))
    return rows


if __name__ == "__main__":
    rows = table()
    with open(FIG_DIR / "stats_paired.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) and k != "sign_test_p" else
                            f"{v:.3g}" if k == "sign_test_p" else v) for k, v in r.items()})
    for r in rows:
        runlvl = f"  runs [{r['run_t_lo']:+.1f}, {r['run_t_hi']:+.1f}]" if r["runs"] > 1 else ""
        print(f"{r['figure']:5s} {r['row']:22s} {r['arm']:6s} vs {r['versus']:6s} {r['rate_arm']:5.1f} vs "
              f"{r['rate_versus']:5.1f}  {signed(r['diff'])} [{signed(r['ci_lo'])}, {signed(r['ci_hi'])}]  "
              f"{r['only_arm']}/{r['only_versus']} p {fmt_p(r['sign_test_p'])}{runlvl}")
    print(f"wrote stats_paired.csv ({len(rows)} rows)")
