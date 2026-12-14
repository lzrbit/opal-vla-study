"""Export the few rendered frames the report's figures use, downsized, from the output of render_rollouts.py.

For every episode render_rollouts.py rendered (picks.json: for each task, the initial states where the first run
listed succeeded and the second failed in the rerun), take the agent-view frames nearest to fixed fractions of the
first run's episode length T (0, 1/4, 1/3, 1/2, 2/3, 3/4, 1) and the episode's own last frame, resize them to 512 px
and write them, with picks.json and the per-run rerun summaries, under EXPORT. Runs on the server:

  source <CODE_ROOT>/v2/env.sh
  python export_frames.py --out <DATA_ROOT>/figure_renders/out --export EXPORT
  tar -C EXPORT -cf - . | ...    (about 10 MB; unpack into techreport/figures/sim/renders)
"""
import argparse
import json
import shutil
from pathlib import Path

from PIL import Image

FRACTIONS = (0, 1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 4, 1)
SIZE = 512


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="the --out folder of render_rollouts.py")
    p.add_argument("--export", required=True)
    args = p.parse_args()
    out, exp = Path(args.out), Path(args.export)
    (exp / "frames").mkdir(parents=True, exist_ok=True)
    (exp / "rollouts").mkdir(exist_ok=True)
    picks = json.loads((out / "picks.json").read_text())
    shutil.copy(out / "picks.json", exp / "picks.json")
    n = 0
    for key, pk in picks.items():
        tid = int(key.split(":")[1])
        for run in pk["runs"]:
            shutil.copy(out / f"{run}_task{tid:02d}.json", exp / "rollouts" / f"{run}_task{tid:02d}.json")
        for idx, init in enumerate(pk["inits"]):
            T = pk["steps"][pk["runs"][0]][idx]
            for run in pk["runs"]:
                name = f"{run}_task{tid:02d}_init{init:02d}"
                done = json.loads((out / "frames" / name / "done").read_text())
                ks = done["frames"]
                want = {min(ks, key=lambda k: abs(k - f * T)) for f in FRACTIONS} | {ks[-1]}
                d = exp / "frames" / name
                d.mkdir(exist_ok=True)
                for k in sorted(want):
                    img = Image.open(out / "frames" / name / f"agent_{k:04d}.jpg").convert("RGB")
                    img.resize((SIZE, SIZE), Image.LANCZOS).save(d / f"agent_{k:04d}.jpg", quality=92)
                    n += 1
                (d / "done").write_text(json.dumps(done))
    print(f"exported {n} frames of {sum(len(p['inits']) * len(p['runs']) for p in picks.values())} episodes to {exp}")


if __name__ == "__main__":
    main()
