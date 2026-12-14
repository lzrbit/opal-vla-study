# Code

Each folder here is an exact copy of a code folder that produced runs of the report. Only `src/` and `scripts/` are
copied, without `__pycache__`, the server's `env.sh` (see `../env.sh.example`) or one operational night-batch script.
Because the copies are byte-identical, their digests match the ones the runs recorded:
- `run_config.json` → `code_sha256`: name and bytes of every `src/opal2/*.py`, sorted by name;
- `eval_config.json` → `eval_code_sha256`: `evaluate.py`, `policy.py`, `libero_pool.py` and `common.py`.

The training code is a single package, `opal2`:

| File | Role |
|---|---|
| `train.py` | LoRA post-training of π0.5 by behavior cloning with the flow-matching loss on one LIBERO suite. It wraps the optimizer with OPAL (`opal.wrap` with an agent backend, `keep` for fixed recipes, or `opal.replay` for program replays). |
| `evaluate.py`, `libero_pool.py` | Closed-loop evaluation: 25 parallel LIBERO environments, fixed initial states, evaluation seed 1000, action chunk 10 with 5 steps executed. |
| `policy.py`, `data.py`, `common.py` | The π0.5 policy with LoRA adapters (LeRobot port of openpi's `pi05_base`), the LeRobot-format LIBERO data and its validation split, and shared paths and helpers. |
| `launch.py` | Admits GPU jobs on a shared server by free memory, then runs them with retries. |
| `agent_info.py` (v2b on) | The extra text given to the agent: facts on short-horizon bias and the action heads (S3), and the averaged-weight validation loss (S4, `ParamAverage`). |
| `probe.py` (v2b on) | Closed-loop success probes during training, on held-out initial states (S1). |
| `branches.py` (v2c–v2f) | Counterfactual branches of 250 updates from a saved training state (S5). |

`scripts/e1_spatial.sh` starts every method (`train <arm> <seed>`, where `<arm>` names the method and `SUITE` sets the
suite), and its header lists all of them. `scripts/e1_evals.sh` evaluates a run's milestones. `scripts/aggregate.py` computes the paired tables, and
`scripts/pick_lr.py` makes the sweep's validation-loss choice.

## Which folder produced which run

`runs.csv` in the dataset lists the folder of every run, matched by the run's recorded digests.

| Folder | What it adds | Runs |
|---|---|---|
| `v2` | Default, Tuned and sweep recipes (`keep`), OPAL (`mailbox` backend), and replays of final or edited programs | 13 runs match every file exactly. 20 more ran this `train.py` but with earlier versions of other source files (our project log records changes only to the job launcher, `launch.py`, in that period): Default on Spatial s3/s4, Object, LIBERO-10 and Goal; OPAL on Spatial s2–s4 and Object; the sweep runs; OPAL from 2× / 4×; and the replays of Spatial s1/s2 |
| `v2b` | OPAL+Info: success probes (S1), validation frames (S2), facts (S3), averaged-weight loss (S4), `opalp*` runs | 27: every OPAL+Info, tuned-start and Scaled Replay run; Tuned on Spatial s1/s2; the 1.6e-3 sweep point; and the interrupted Goal runs |
| `v2c` | counterfactual branches (S5), C1 validation, variant M1 | 7 |
| `v2d` | a branch smoke test | 1 |
| `v2e` | branches with a warm-up of the multiple (C1c) | 2 |
| `v2f` | variant M3 | 2 |
| `v2g` | `v2b` with probes on averaged weights described to the agent (same `train.py` as `v2b`) | 1 (`e1_10_opalp8x_s0_s4p`) |

Ten runs used an earlier `train.py`. Each run's exact script is in its dataset folder
(`opal/workspace/reference/training_script_train.py`), and copies and diffs are in [`history/`](history/):

| `train.py` sha256 | Runs | Difference to the released code |
|---|---|---|
| `e3bf4d99` | Default and OPAL on Spatial s0/s1 | It lacks the `replay` / `replay-program` backends that were added later to `v2` ([diff](history/train_e3bf4d99_to_v2.diff)). Nothing else differs. |
| `394d74b1` | Default on Spatial s2, Default 2× on Spatial s0, replay on Spatial s0 | It lacks the `replay-program` backend ([diff](history/train_394d74b1_to_v2.diff)). Nothing else differs. |
| `a34b4ea7` | three supplementary LIBERO-10 checks (`_c0` runs, an edited-program replay) | This is the `v2b` line before the S3/S4 texts and `ParamAverage` moved from `train.py` to `agent_info.py`; apart from that, only comments differ ([diff](history/train_a34b4ea7_to_v2b.diff)). |

## Machine-specific defaults

`common.py` keeps the default paths of our server (`DATA_ROOT`, `OPAL2_BASE_POLICY`, `OPAL2_LIBERO_DATA`), because
changing them would change the recorded digests. Set the three environment variables instead (see
`../env.sh.example`). `launch.py` reads `OPAL2_ALLOWED_GPUS`, `OPAL2_FORBIDDEN_GPUS`, `OPAL2_SLOTS` and
`OPAL2_GPU_GROUPS*`. These encode the sharing rules of our server, so set them for yours.
