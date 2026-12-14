# Analysis: figures, tables and statistics of the report

Every result figure and the main table of the report are produced here, from three small files in `data/`:

| File | Contents | Exported by |
|---|---|---|
| `data/u6000_episodes.json` | per-episode success of every final (update 6,000) evaluation: `{eval: [[task, initial state, seed, success], ...]}` | `export/export_u6000.py` |
| `data/curves.json` | per run: learning rate of the largest LoRA group at every logged update, validation losses, milestone evaluations | `export/export_curves.py` |
| `data/agent_runs.json` | per agent run: OPAL events, the agent's decisions (text, files written, cost), every program version, final notes, learning rates per group | `export/export_agent.py` |

To export them again from the Hugging Face dataset:

```bash
DATA_ROOT=/path/to/opal-vla-study python3 export/export_u6000.py > data/u6000_episodes.json
DATA_ROOT=/path/to/opal-vla-study python3 export/export_curves.py > data/curves.json
DATA_ROOT=/path/to/opal-vla-study python3 export/export_agent.py > data/agent_runs.json
```

## Scripts

All scripts use only `matplotlib` and `numpy` (`gen_fig9_rollouts.py` also uses `Pillow`, and stores its frames as JPEG if `PyMuPDF` is installed). They write PDF and PNG
files next to themselves, and they use Arial when it is installed.

| Script | Report |
|---|---|
| `gen_table2_main.py` | Table: closed-loop success of every run, in three comparisons with Tuned (`TABLE_main.tex`, `TABLE_main.md`) |
| `gen_fig1_success.py` | Figure: closed-loop success of every method on Spatial, Object and LIBERO-10 (`results_success.pdf` in the report) |
| `gen_fig2_lr.py` | Figure: learning-rate schedules of every method, and each run's mean learning rate against its success (`lr_magnitude.pdf`) |
| `gen_fig3_replay.py` | Figure: scaling the agents' programs to the tuned magnitude removes the gap (`replay.pdf`) |
| `gen_fig4_signals.py` | Figure: mid-run evidence, i.e. validation loss and success during training (`signals.pdf`) |
| `gen_fig5_given_magnitude.py` | Figure: given the tuned magnitude, the agent stays close to Tuned (`given_magnitude.pdf`) |
| `gen_fig6_agent_lr.py` | Figure: learning rate of 18 agent runs relative to Tuned (`agent_lr.pdf`) |
| `gen_fig7_decisions.py` | Figure: one agent run, decision by decision (`decisions.pdf`) |
| `gen_fig8_programs.py` | Figure: the starting program, the agent's rewrites in order, and its final programs (`programs.pdf`) |
| `gen_fig9_rollouts.py` | Figure: re-simulated episodes of Tuned and OPAL from the same initial state (`rollouts.pdf`); needs the rendered frames, see below |
| `stats_paired.py` | the paired comparisons drawn in the replay and tuned-start figures (`stats_paired.csv`) |

`opal_data.py` maps every method (an *arm* in the code), suite and seed to its run, and implements the paired statistics used throughout:
- paired differences over the same (task, initial state) episodes;
- exact sign (McNemar) tests;
- Wilson intervals;
- run-level t intervals.

`paper_plot_style.py` sets the shared style.

`sim/render_rollouts.py` re-simulates evaluation episodes of chosen runs and renders them, for the qualitative
rollout figures. Re-simulation on a GPU is not bit-identical to the original evaluation, so the script reports how
many episodes reproduce their original outcome (`data/fig9_data.csv`). The rollout figure shows only episodes whose
re-simulated outcome matches the original evaluation for both runs.

`sim/export_frames.py` copies the few frames the figures use, downsized to 512 px, out of the render folder
(about 10 MB). `gen_fig9_rollouts.py` reads them from the folder named by `OPAL_RENDERS`:

```bash
# on a GPU machine with the code environment and the final adapters
python sim/render_rollouts.py --out OUT --stage all --jobs l10:7:<tuned run>,<opal run> ...
python sim/export_frames.py --out OUT --export renders
# anywhere; or use the same frames from the dataset: OPAL_RENDERS=<dataset>/renders
OPAL_RENDERS=renders python3 gen_fig9_rollouts.py
```
