# Reproducing the experiments

Training on GPUs is not bit-reproducible: two runs with the same seed and recipe can differ by a few points of
closed-loop success. The report therefore pairs evaluations and replicates key comparisons over seeds. Its appendix on
evaluation noise quantifies the variation.

## 1. Environment

1. Install the packages in `requirements.txt` (Python 3.12). PyTorch must match your CUDA version.
2. Get the π0.5 base checkpoint from openpi (`gs://openpi-assets/checkpoints/pi05_base`, BF16) and convert it to the
   LeRobot format (openpi's JAX-to-PyTorch conversion, then LeRobot's π0.5 format). LeRobot's own port,
   `lerobot/pi05_base`, should also work, but we did not test it.
3. Get the LIBERO demonstrations in the LeRobot v3.0 format: 1,693 episodes and 273,465 frames at 10 fps, covering
   all four suites.
4. Copy `env.sh.example` to `code/<folder>/env.sh`, edit the paths, and `source` it. Use `code/v2` for the
   Default/Tuned/OPAL methods and `code/v2b` for the OPAL+Info methods (see `code/README.md`).

## 2. Training runs

Every method is one command from the code folder (the code calls a method an *arm*). `SUITE` selects the suite: `libero_spatial` (default),
`libero_object`, `libero_10` or `libero_goal`. Each line starts one 6,000-update run. Runs are written to
`$DATA_ROOT/runs/e1_<suite>_<arm>_s<seed>`, and milestone adapters are saved every 1,000 updates.

```bash
cd code/v2 && source env.sh
SUITE=libero_spatial bash scripts/e1_spatial.sh train static 1     # Default: cosine, peak 1e-4
SUITE=libero_spatial bash scripts/e1_spatial.sh train lr8e-4 1     # Tuned: peak 8e-4
SUITE=libero_spatial bash scripts/e1_spatial.sh train lr4e-4 0     # a sweep point (also lr5e-5, static2x, lr1.6e-3)
SUITE=libero_spatial bash scripts/e1_spatial.sh train opal 1       # OPAL; needs a broker (section 3)
```

The OPAL+Info methods use `code/v2b`. The success probes need the probe states of the dataset (`probe_states/`) in
`$DATA_ROOT/probe_states/`.

```bash
cd code/v2b && source env.sh
# OPAL+Info: probes (S1), 2048 validation frames (S2), facts (S3), averaged-weight loss (S4)
RUN_SUFFIX=_s4 EXTRA="--avg-tau 250" bash scripts/e1_spatial.sh train opalp 1
# OPAL+Info (tuned start): the same from peak 8e-4
RUN_SUFFIX=_s4 EXTRA="--avg-tau 250" bash scripts/e1_spatial.sh train opalp8x 1
# Scaled Replay: a final OPAL+Info program with every learning rate multiplied by one constant, without an agent.
# The programs are in the dataset (programs/s14x-*); copy them to $DATA_ROOT/programs/.
EXTRA="--val-frames 2048 --avg-tau 250" bash scripts/e1_spatial.sh train prog-s14x-spatial-s1 1
```

The exact arguments of every run of the report are in its `run_config.json` in the dataset.

## 3. Agent runs

Start a broker on a workstation with Claude Code or Codex before starting an agent run (see
[`broker/README.md`](../broker/README.md)). Training waits at each of about 46 decision points until the broker writes
the agent's reply. For parallel agent runs, give each run its own mailbox (`MAILBOX=$DATA_ROOT/mailbox2 ...`) and its
own broker.

## 4. Evaluation and tables

```bash
bash scripts/e1_evals.sh e1_spatial_lr8e-4_s1          # u2000 and u4000 at 20 per task, u6000 at 50 per task
python3 scripts/aggregate.py --suite spatial --ref opal --evals $DATA_ROOT/evals   # per method and seed, paired tests
```

Each evaluation runs 25 LIBERO environments in parallel with evaluation seed 1000, action chunk 10 and 5 executed
steps, on 50 fixed initial states per task. The summary is written to `$DATA_ROOT/evals/<run>_u6000_n50/summary.json`.
To re-evaluate a released adapter directly, run:

```bash
python -m opal2.evaluate --adapter <dataset>/adapters/<run> --suite libero_spatial --episodes-per-task 50 --envs 25 --out <dir>
```

## 5. Figures

See [`analysis/README.md`](../analysis/README.md). The figures and tables need only the exported data files, which are
included, and no GPU. The one exception is the rollout figure (`gen_fig9_rollouts.py`): it reads the rendered frames
in the dataset's `renders/` folder, which `analysis/sim/render_rollouts.py` and `analysis/sim/export_frames.py` made on a GPU.
