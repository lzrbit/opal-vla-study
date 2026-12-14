# Can an Optimizer Agent Replace a Learning-Rate Sweep?

Code, analysis scripts and the report source of

> **Can an Optimizer Agent Replace a Learning-Rate Sweep? A Diagnostic Study of Agent-in-the-Loop Optimization for VLA Post-Training**<br>
> Zirui Li, Ziwei Liu, Chen Lv. Nanyang Technological University. Technical report, December 2026.<br>
> arXiv link coming soon · Runs, agent logs, evaluations and LoRA adapters: [Hugging Face `lzrbit/opal-vla-study`](https://huggingface.co/datasets/lzrbit/opal-vla-study)

Agent-in-the-loop optimizers let a coding agent rewrite the optimizer while a model trains. We test whether this works
for post-training a pretrained vision-language-action (VLA) policy. We fine-tune π0.5 with LoRA on the four LIBERO suites,
using the official [OPAL](https://github.com/xingjian-bai/opal) package (opal-optimizer 0.3.10, unmodified). Every
configuration is evaluated on the same 500 paired episodes. The key comparisons are replicated across training seeds,
under decision rules fixed in advance.

- Started from a default recipe, OPAL ends **14.8–34.8 points below** a learning rate chosen by a single offline sweep
  on one suite.
- Scaling the agents' final programs to the tuned learning-rate **magnitude** shrinks a pooled 12.1-point gap
  (five runs) to 0.2 points.
- The evidence the agent sees mid-run mostly favors smaller learning rates until late in the run, a short-horizon bias.
- When the agent is given the magnitude, it stays close to the tuned schedule but does not exceed it.

This is an independent study and is not affiliated with the authors of OPAL.

## Main result

Closed-loop success rate (%) after 6,000 updates, in three comparisons, each with the same-seed Tuned run as
reference. Each cell is one training run evaluated on 500 paired episodes (10 tasks × 50 fixed initial states).

**Starting from the default learning rate**

| Method | Spatial s0 | s1 | s2 | Object s0 | LIBERO-10 s0 | Goal s0 |
|---|---|---|---|---|---|---|
| Default (cosine, peak 1e-4) | 32.2 | 40.4 | 36.6 | 52.2 | 17.0 | 55.6 |
| OPAL | 45.6 | 41.4 | 57.4 | 64.4 | 17.8 | 56.4‡ |
| OPAL+Info | 71.2† | 63.0 | 56.4 | 66.0 | 21.2† | § |
| Tuned (cosine, peak 8e-4) | 71.4 | 76.2 | 72.2 | 80.0 | 38.6 | 73.0 |

**Scaled Replay, at the tuned magnitude**

| Method | Spatial s0 | s1 | s2 | Object s0 | s1 | s2 | LIBERO-10 s0 | s1 |
|---|---|---|---|---|---|---|---|---|
| Tuned | 71.4 | 76.2 | 72.2 | 80.0 | 80.4 | 82.8 | 38.6 | 36.0 |
| Scaled Replay | 72.0† | 74.2 | 73.8 | 85.2 | 81.6 | 82.6 | 32.2† | 33.6† |

**OPAL+Info started at the tuned magnitude**

| Method | Spatial s1 | Object s0 | s1 | s2 | LIBERO-10 s0 |
|---|---|---|---|---|---|
| Tuned | 76.2 | 80.0 | 80.4 | 82.8 | 38.6 |
| OPAL+Info (tuned start) | 75.2 | 85.8 | 80.8 | 79.6 | 30.6† |

† in-sample: OPAL+Info was developed on this seed, or the replayed program comes from it. ‡ The OPAL agent on Goal is
gpt-6-astra; all others are Claude Opus 5.5. § The OPAL+Info run on Goal lost its agent at decision 34 of 46 and is
not reported. Default and OPAL were also run on Spatial seeds 3 and 4 (Default 41.8 and 32.4, OPAL 36.0 and 46.2).

## Repository layout

| Path | Contents |
|---|---|
| [`code/`](code/README.md) | Training and evaluation code. These are exact copies of the folders that produced the runs; [code/README.md](code/README.md) lists which run came from which folder. |
| [`broker/`](broker/README.md) | Scripts that served the agent's decisions from a workstation, using `opal broker` with Claude Code or Codex. |
| [`analysis/`](analysis/README.md) | Scripts for every figure, table and paired statistic in the report, plus the small exported data files they read. |
| [`report/`](report/) | LaTeX source of the report. |
| [`docs/REPRODUCE.md`](docs/REPRODUCE.md) | How to rerun each experiment, and how run names map to the report. |

## Data and weights

Everything is in one Hugging Face dataset, [`lzrbit/opal-vla-study`](https://huggingface.co/datasets/lzrbit/opal-vla-study):
- **Run records** (about 270 MB) of 83 training runs:
  - each run's configuration, training log, metrics and validation losses;
  - for every agent run, the full OPAL folder: every prompt and reply of the agent, every program version, the
    agent's notes and the event log;
  - per-episode results of every closed-loop evaluation;
  - the replayed programs, the success-probe states and the sweep choice;
  - the re-simulated episodes behind the rollout figure (`renders/`: outcomes and 512-pixel camera frames).
- **LoRA adapters** in `adapters/` (about 4.3 GB): the final adapter (update 6,000) of 67 runs. Each one can be
  re-evaluated with `code/v2/src/opal2/evaluate.py`.

The run records are under CC BY 4.0. The adapters are fine-tuned from π0.5, whose vision-language backbone is
PaliGemma, so they are under the Gemma Terms of Use (see `LICENSE.md` in the dataset).

## Quick start: regenerate the figures and tables (no GPU)

```bash
cd analysis
python3 -m pip install matplotlib numpy
python3 gen_table2_main.py      # main results table (LaTeX and Markdown)
python3 gen_fig6_agent_lr.py    # any gen_*.py; outputs are written next to the scripts
python3 stats_paired.py         # the paired comparisons drawn in the replay and tuned-start figures
python3 -m pip install pillow
OPAL_RENDERS=/path/to/opal-vla-study/renders python3 gen_fig9_rollouts.py   # rollout frames from the dataset
```

The scripts read `analysis/data/`, which was exported from the dataset by `analysis/export/*.py`; see
[analysis/README.md](analysis/README.md).

## Rerunning experiments (GPU)

On an A100 40 GB that is not shared with other jobs:
- one 6,000-update run takes about 3.5–4 hours;
- a 500-episode evaluation takes 40–85 minutes (LIBERO-10 episodes are the longest).

Agent runs also pause at each of their ~46 decisions, typically for a few minutes. They need a machine that runs
`opal broker` with a logged-in Claude Code or Codex CLI. See [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Citation

```bibtex
@techreport{li2026optimizeragent,
  title       = {Can an Optimizer Agent Replace a Learning-Rate Sweep? A Diagnostic Study of Agent-in-the-Loop Optimization for VLA Post-Training},
  author      = {Li, Zirui and Liu, Ziwei and Lv, Chen},
  institution = {Nanyang Technological University},
  year        = {2026}
}
```

## License

The code in this repository is released under the MIT License (see [LICENSE](LICENSE)). Third-party components keep
their own licenses (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). In particular, the π0.5 base weights and
the LIBERO data are not redistributed here. The data and adapters on Hugging Face have their own licenses (see
`LICENSE.md` in the dataset).
