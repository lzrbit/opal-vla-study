"""π0.5 + LoRA post-training (behavior cloning with the flow-matching loss) on one LIBERO suite.

The optimizer is optionally wrapped by the official OPAL reactive optimizer (opal-optimizer 0.3.10, unmodified):
  --backend plain          no OPAL; gradient clipping in the loop
  --backend keep           opal.wrap(..., backend="keep"): no agent, must reproduce `plain`
  --backend mailbox:<dir>  opal.wrap(..., backend="mailbox:<dir>"): the agent is served by `opal broker` elsewhere
  --backend replay:<run>   opal.replay(final program of an earlier OPAL run folder, e.g. runs/x/opal): no agent
  --backend replay-program:<dir>  opal.replay of one program folder (an edited copy, for ablations): no agent

Resumable: checkpoints hold the LoRA adapter, optimizer and scheduler (or OPAL) state, RNG states and the update count;
the data order is a function of (data_seed, sample position), so a resumed run sees the same batches.

--probe-states <file> (S1, 2026-11-29; off by default): at one validation time in about every --probe-every updates
from --probe-start on, a closed-loop success probe (probe.py: fixed episodes in simulation from initial states that
are not among the test's) runs with the current parameters, and its success rate is reported with the validation loss
as the validation accuracy.

--facts s3 (S3, 2026-11-30; off by default): two general facts (S3_FACTS) appended to the task description OPAL's
agent reads: the short-horizon bias of mid-training learning-rate cuts, and what the action heads are.

--avg-tau <updates> (S4, 2026-11-30; off by default): an exponential moving average of the trained parameters with
this time constant is kept on the card (ParamAverage; the training never reads it). At every validation the loss of the
averaged parameters on the same frames with the same noise is measured too (the averaged values are copied into the
parameters for that evaluation and the exact values copied back), recorded as avg_val_loss and passed to OPAL with
opt.log (shown to the agent in runs with one; S4_FACTS describes it). The average is saved with every checkpoint
(param_avg.pt, so a resumed run continues it) and, as an adapter, with every milestone (adapter_avg).

--stop-at <update>: stop (not retryable) at this update, after a checkpoint; a later launch without it continues.
--val-seed <int>: the validation times come from this seed, not a random one, so that runs without an agent can share
them (for paired readings, e.g. C0 2026-11-30); refused with an agent.
"""
import argparse
import contextlib
import hashlib
import math
import os
import random
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

from . import data as D
from . import policy as P
from .common import (BASE_POLICY, EXIT_RETRY, EXIT_STOPPED, append_jsonl, now, seed_everything,
                     validation_updates, write_json)

GOAL = ("LoRA post-training of the pi0.5 vision-language-action robot policy (the pretrained base, never trained on "
        "LIBERO) by behavior cloning with its flow-matching loss on {suite} demonstrations; judged by the closed-loop "
        "task success rate in simulation over 500 episodes ({n_tasks} tasks x 50 fixed initial states) after the last "
        "update.")

# Learning-rate schedule (LambdaLR). The constants are set from the command line in main(); task_facts repeats them.
WARMUP_UPDATES = 500
TOTAL_UPDATES = 6000
FINAL_LR_FRACTION = 0.1


# Linear warmup over WARMUP_UPDATES, then cosine decay to FINAL_LR_FRACTION x peak at TOTAL_UPDATES.
# (No docstring: OPAL copies this function's source into its starting updater.py.)
def lr_lambda(step):
    if step < WARMUP_UPDATES:
        return (step + 1) / WARMUP_UPDATES
    progress = min(1.0, (step - WARMUP_UPDATES) / max(1, TOTAL_UPDATES - WARMUP_UPDATES))
    return FINAL_LR_FRACTION + (1.0 - FINAL_LR_FRACTION) * 0.5 * (1.0 + math.cos(math.pi * progress))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--steps", type=int, default=6000, help="optimizer updates")
    p.add_argument("--batch", type=int, default=16, help="samples per micro-batch")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4, help="peak learning rate, every group")
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--final-lr-fraction", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--chunk", type=int, default=10, help="action chunk (openpi action_horizon)")
    p.add_argument("--n-action-steps", type=int, default=5, help="actions executed per chunk at deployment")
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-scope", choices=["all", "expert"], default="all",
                   help="all: LoRA on the language model and the action expert; expert: action expert only")
    p.add_argument("--seed", type=int, default=0, help="torch seed (flow noise/time)")
    p.add_argument("--data-seed", type=int, default=0, help="split, data order and validation frames")
    p.add_argument("--holdout-per-task", type=int, default=2)
    p.add_argument("--val-every", type=int, default=250, help="about one validation per this many updates")
    p.add_argument("--val-frames", type=int, default=256)
    p.add_argument("--backend", default="plain")
    p.add_argument("--decisions", type=int, default=None, help="OPAL decisions (default: OPAL's own choice)")
    p.add_argument("--every", type=int, default=50, help="OPAL check interval")
    p.add_argument("--ckpt-every", type=int, default=250)
    p.add_argument("--milestone-every", type=int, default=1000, help="keep the adapter at multiples of this")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--mem-frac", type=float, default=float(os.environ.get("OPAL2_MEM_FRAC", "0") or 0))
    p.add_argument("--yield-below-mb", type=int, default=3072,
                   help="checkpoint and exit (retryable) when the card's free memory stays below this")
    p.add_argument("--max-updates-this-run", type=int, default=0, help="stop (retryable) after this many updates")
    # S1 (2026-11-29). Every new argument defaults to None: a resume compares the arguments with the first launch's,
    # where an argument that did not exist yet reads as None.
    p.add_argument("--probe-states", default=None, help="closed-loop success probe: initial-state file of "
                   "`python -m opal2.probe make-states`; its success rate is reported as the validation accuracy")
    p.add_argument("--probe-per-task", type=int, default=None, help="probe episodes per task (default 8)")
    p.add_argument("--probe-envs-per-task", type=int, default=None, help="probe environments per task (default 1)")
    p.add_argument("--probe-start", type=int, default=None, help="first probe after this update (default 750)")
    p.add_argument("--probe-every", type=int, default=None, help="one probe in about every N updates (default 500)")
    # S3 (2026-11-30)
    p.add_argument("--facts", default=None, choices=["s3"], help="extra general facts in OPAL's task description "
                   "(s3: S3_FACTS)")
    # S4 (2026-11-30)
    p.add_argument("--avg-tau", type=int, default=None, help="also measure avg_val_loss, the validation loss of an "
                   "exponential moving average of the trained parameters with this time constant in updates (e.g. 250)")
    p.add_argument("--stop-at", type=int, default=None, help="stop (not retryable) at this update; a later launch "
                   "without it continues the run")
    p.add_argument("--val-seed", type=int, default=None, help="draw the validation times from this seed instead of a "
                   "random one, so that runs can share them (only without an agent, which must not predict them)")
    return p.parse_args(argv)


PROBE_DEFAULTS = {"per_task": 8, "envs_per_task": 1, "start": 750, "every": 500}
# card memory a probe needs on top of the training: per environment (renderer, outside this process; evaluations:
# 15 environments ~8.2 GB, 2026-11-30) and for inference inside this process
PROBE_MB_PER_ENV = 600
PROBE_MB_EXTRA = 1536

# S3 (2026-11-30): general facts for OPAL's task description (--facts s3). The first is a published, general effect
# (Wu, Ren, Liao and Grosse, "Understanding Short-Horizon Bias in Stochastic Meta-Optimization", ICLR 2018), with the
# loss pattern of constant-then-decay schedules (Hägele et al., "Scaling Laws and Compute-Optimal Training Beyond Fixed
# Training Durations", NeurIPS 2024; added the same day after the Libero-10 decision log, where three cuts were each
# read as an improvement because the loss dropped right after them); the second describes the model. Neither says how
# to set anything, and nothing here comes from this project's own runs (no learning rate, no result of the sweeps or of
# the ablations).
S3_FACTS = (
    " Two general facts. (1) Short-horizon bias (Wu et al., ICLR 2018): lowering the learning rate in the middle of "
    "training usually lowers the training and validation loss within a few hundred updates, because the updates "
    "become less noisy; that immediate drop does not show that the loss or the success rate after the last update "
    "will be better, since a run that keeps a higher learning rate for longer can still end lower once its learning "
    "rate is annealed. Readings taken soon after a learning-rate change therefore say little about that change's "
    "effect on the final result. This holds for success rates measured during training as well as for losses. "
    "Likewise, a loss that stalls at a fixed learning rate and then drops right after a cut is the usual pattern "
    "whether or not the cut improves the final result: with a constant learning rate followed by a final decay, the "
    "loss improves only slowly during the constant phase and drops sharply during the decay, and such runs end about "
    "as well as cosine schedules (Hägele et al., NeurIPS 2024). (2) action_heads are the only trained parameters that "
    "act directly on the action "
    "chunk and the flow-matching time: action_in_proj maps the noisy action chunk into the action expert, "
    "action_out_proj maps the expert's output to the predicted flow, and time_mlp_in and time_mlp_out embed the "
    "time; like the rest of the model they come from pretraining on other robots."
)

# S4 (2026-11-30): what the agent is told about avg_val_loss (--avg-tau). It describes a measurement and one published,
# general fact (Defazio et al., "The Road Less Scheduled", NeurIPS 2024: averaged iterates can replace a decaying
# schedule); it says nothing about how to set anything.
S4_FACTS = (
    " Also measured at every validation, and shown as avg_val_loss: the validation loss, on the same frames with the "
    "same noise, of an exponential moving average of the trained parameters (time constant {tau} updates, started from "
    "the initial parameters at update 0); it is only measured, the training never uses it. Averaging removes much of "
    "the noise of the updates, so this reading is closer to the loss the run would reach if its learning rate were "
    "annealed now (averaged iterates can stand in for a decaying schedule: Defazio et al., NeurIPS 2024); it lags the "
    "current parameters by about {tau} updates, so it reads higher than the validation loss while that still falls "
    "fast."
)


class ParamAverage:
    """S4: an exponential moving average (float32, on the card) of the trained parameters, updated after every update.
    The training never reads it: it is copied into the parameters only to measure avg_val_loss or to save it as an
    adapter, and the parameters get back their exact values right after (swapped_in)."""

    def __init__(self, policy, tau):
        named = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
        self.names = [n for n, _ in named]
        self.params = [p for _, p in named]
        self.tau = int(tau)
        with torch.no_grad():
            self.avg = [p.detach().float().clone() for p in self.params]

    @torch.no_grad()
    def update(self):
        torch._foreach_lerp_(self.avg, [p.detach().float() for p in self.params], 1.0 / self.tau)

    @contextlib.contextmanager
    def swapped_in(self):
        with torch.no_grad():
            saved = [p.detach().clone() for p in self.params]
            for p, a in zip(self.params, self.avg):
                p.copy_(a)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, s in zip(self.params, saved):
                    p.copy_(s)

    def state_dict(self):
        return {"tau": self.tau, "avg": {n: a.detach().cpu() for n, a in zip(self.names, self.avg)}}

    def load_state_dict(self, state):
        avg = state["avg"]
        if set(avg) != set(self.names) or int(state["tau"]) != self.tau:
            raise SystemExit(f"parameter average: saved tau {state['tau']} / {len(avg)} tensors, this run tau "
                             f"{self.tau} / {len(self.names)} tensors (differing names, first 5: "
                             f"{sorted(set(avg) ^ set(self.names))[:5]})")
        with torch.no_grad():
            for n, a in zip(self.names, self.avg):
                a.copy_(avg[n])


def probe_updates(val_at, steps, start, every):
    """The validation updates that also run the probe: the first validation after each of start, start + every, ...
    (so at irregular times, like the validations themselves), never the final update."""
    vs = sorted(v for v in val_at if v < steps)
    at = set()
    for t in range(start, steps, every):
        nxt = [v for v in vs if v > t]
        if nxt:
            at.add(nxt[0])
    return at


# Arguments that may differ between the first launch and a resume.
RESUME_FREE = {"workers", "mem_frac", "yield_below_mb", "max_updates_this_run", "log_every", "stop_at"}


class GpuWatch(threading.Thread):
    """Polls the physical card's free memory; sets `yield_now` after two consecutive low readings.

    While `probing` is set (a success probe runs, and its environments' renderers take memory on the card outside
    this process), it polls every 5 s and a single low reading sets `probe_abort` instead: the probe stops and frees
    that memory, and only readings taken after the probe count towards a yield, so that the probe's own memory never
    makes the training give up its card (smoke test 2026-11-30: a probe next to a 16 GB neighbour left 2.75 GB free
    and the run yielded at u79)."""

    def __init__(self, physical, below_mb, period=30):
        super().__init__(daemon=True)
        self.physical, self.below_mb, self.period = physical, below_mb, period
        self.yield_now = threading.Event()
        self.probing = threading.Event()
        self.probe_abort = threading.Event()
        self.last_free = None

    def run(self):
        low = 0
        while not self.yield_now.is_set():
            probing = self.probing.is_set()
            try:
                out = subprocess.run(["nvidia-smi", "-i", str(self.physical), "--query-gpu=memory.free",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
                self.last_free = int(out.stdout.strip().splitlines()[0])
                if probing:
                    low = 0
                    if self.last_free < self.below_mb:
                        self.probe_abort.set()
                else:
                    low = low + 1 if self.last_free < self.below_mb else 0
                    if low >= 2:
                        self.yield_now.set()
            except Exception:
                pass
            time.sleep(5 if probing else self.period)


def code_digest():
    h = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


@torch.no_grad()
def validate(policy, preprocessor, batches, seed):
    """Mean flow-matching loss on the fixed validation frames, with fixed noise/time; training RNG is restored."""
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    torch.manual_seed(seed)
    was_training = policy.training
    policy.eval()
    total, count = 0.0, 0
    for raw in batches:
        batch = preprocessor(D.images_to_float(dict(raw)))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss, _ = policy(batch)
        n = int(batch["action"].shape[0])
        total += float(loss.float()) * n
        count += n
    policy.train(was_training)
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state(cuda_rng)
    return total / count


def latest_checkpoint(run):
    import json

    pointer = run / "ckpt" / "latest.json"
    if not pointer.exists():
        return None
    info = json.loads(pointer.read_text())
    folder = run / info["dir"]
    return info | {"path": folder} if folder.exists() else None


def save_checkpoint(run, update, policy, optimizer, scheduler, opt, wrapped, milestone_every, avg=None):
    ck = run / "ckpt"
    final = ck / f"u{update:06d}"
    tmp = ck / f"u{update:06d}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    policy.save_pretrained(str(tmp / "adapter"))
    state = {"update": update, "scheduler": scheduler.state_dict(), "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state()}
    if wrapped:
        torch.save(opt.state_dict(), tmp / "opal_state.pt")
    else:
        state["optimizer"] = optimizer.state_dict()
    torch.save(state, tmp / "trainer_state.pt")
    if avg is not None:
        torch.save(avg.state_dict(), tmp / "param_avg.pt")
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    write_json(ck / "latest.json", {"update": update, "dir": f"ckpt/{final.name}", "time": now()})
    if milestone_every and update and update % milestone_every == 0:
        dest = run / "milestones" / f"u{update:06d}"
        part = run / "milestones" / f".u{update:06d}.part"
        shutil.rmtree(part, ignore_errors=True)
        shutil.copytree(final / "adapter", part / "adapter")
        if avg is not None:  # the averaged parameters as an adapter too, for a later evaluation of them
            with avg.swapped_in():
                policy.save_pretrained(str(part / "adapter_avg"))
        shutil.rmtree(dest, ignore_errors=True)
        os.replace(part, dest)  # readers waiting for dest/adapter never see a half-copied adapter
    for old in sorted(ck.glob("u??????"))[:-2]:  # keep the two newest full checkpoints
        shutil.rmtree(old, ignore_errors=True)


def load_state(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def main(argv=None):
    global WARMUP_UPDATES, TOTAL_UPDATES, FINAL_LR_FRACTION
    import json

    args = parse_args(argv)
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    metrics_path = run / "metrics.jsonl"
    config_path = run / "run_config.json"
    val_seed = None
    if config_path.exists():
        first_cfg = json.loads(config_path.read_text())
        val_seed = first_cfg.get("val_seed")
        first = first_cfg["args"]
        diff = {k: (first.get(k), v) for k, v in vars(args).items() if k not in RESUME_FREE and first.get(k) != v}
        if diff:
            raise SystemExit(f"run {run} was started with different arguments: {diff}")
    WARMUP_UPDATES, TOTAL_UPDATES, FINAL_LR_FRACTION = args.warmup, args.steps, args.final_lr_fraction
    if args.val_seed is not None and args.backend.startswith("mailbox:"):
        raise SystemExit("--val-seed is for runs without an agent: an agent must not be able to predict the times")

    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, 0)
    seed_everything(args.seed)

    # ---- data
    t0 = time.time()
    episodes = D.suite_episodes(args.suite)
    n_tasks = len({tid for _, tid, _ in episodes})
    train_eps, val_eps = D.split_episodes(episodes, args.holdout_per_task, args.data_seed)
    train_ds = D.make_dataset(train_eps, args.chunk)
    val_ds = D.make_dataset(val_eps, args.chunk)
    val_batches, val_idx = D.fixed_batches(val_ds, args.val_frames, args.batch, args.data_seed)
    print(f"[{now()}] data: {len(train_eps)} train / {len(val_eps)} validation demonstrations, "
          f"{len(train_ds)} / {len(val_ds)} frames ({time.time() - t0:.0f}s)", flush=True)

    # ---- model
    ckpt = latest_checkpoint(run)
    start = int(ckpt["update"]) if ckpt else 0
    if ckpt and start >= args.steps:
        print(f"[{now()}] already finished ({start} updates)", flush=True)
        return 0
    t0 = time.time()
    policy, cfg = P.load_policy(chunk_size=args.chunk, n_action_steps=args.n_action_steps, device=device,
                                adapter=(ckpt["path"] / "adapter") if ckpt else None, lora_rank=args.lora_rank,
                                trainable=True, lora_scope=args.lora_scope)
    policy.train()
    from lerobot.policies.factory import make_pre_post_processors

    preprocessor, _ = make_pre_post_processors(cfg, pretrained_path=str(BASE_POLICY),
                                               preprocessor_overrides={"device_processor": {"device": device}})
    groups = P.param_groups(policy)
    n_trainable = sum(p.numel() for g in groups for p in g["params"])
    print(f"[{now()}] model ready in {time.time() - t0:.0f}s; trainable {n_trainable / 1e6:.2f}M in "
          f"{[(g['name'], sum(p.numel() for p in g['params'])) for g in groups]}", flush=True)
    avg = ParamAverage(policy, args.avg_tau) if args.avg_tau else None  # S4; a resumed run loads it below

    probe = None
    if args.probe_states:
        from .probe import Probe

        pick = lambda value, key: PROBE_DEFAULTS[key] if value is None else value
        probe_start, probe_every = pick(args.probe_start, "start"), pick(args.probe_every, "every")
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state())
        probe = Probe(args.suite, args.probe_states, per_task=pick(args.probe_per_task, "per_task"),
                      envs_per_task=pick(args.probe_envs_per_task, "envs_per_task"), cfg=cfg, device=device)
        # training draws the same random numbers with or without a probe
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        torch.cuda.set_rng_state(rng[3])
        if probe.n_tasks != n_tasks:
            raise SystemExit(f"{args.probe_states}: {probe.n_tasks} tasks, the suite has {n_tasks}")

    optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(args.beta1, args.beta2), eps=1e-8,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    wrapped = args.backend != "plain"
    opt = optimizer
    if wrapped:
        import opal

        frames = len(train_ds)
        batch_total = args.batch * args.grad_accum
        task_facts = (
            f"Data: {frames} frames from {len(train_eps)} demonstrations of {n_tasks} LIBERO tasks ({args.suite}); "
            f"each update averages the loss over {batch_total} frames drawn without replacement within an epoch "
            f"(about {args.steps * batch_total / frames:.1f} epochs in total, a new shuffle every epoch). "
            f"Loss: flow matching on the normalized {args.chunk}-step action chunk, mean over the chunk and the "
            f"7 action dimensions; noise and time are random per sample. Learning rate: linear warmup over "
            f"{args.warmup} updates to {args.lr:g}, then cosine decay to {args.final_lr_fraction:g} x peak at update "
            f"{args.steps}. Parameter groups: "
            + (f"vlm_lora = rank-{args.lora_rank} LoRA on the PaliGemma language model; " if args.lora_scope == "all"
               else "the vision-language model is frozen; ")
            + f"expert_lora = rank-{args.lora_rank} LoRA on the action expert; action_heads = full-rank action and time "
            f"projections. bf16 autocast; LoRA weights are float32. Validation: flow-matching loss on {len(val_idx)} "
            f"frames of {len(val_eps)} held-out demonstrations with fixed noise. "
            + ("Success is measured only after training, in a separate process." if probe is None else
               f"Validation accuracy: the closed-loop task success rate of the current parameters in simulation over "
               f"{probe.n_episodes} episodes ({n_tasks} tasks x {probe.per_task} initial states drawn at random for "
               f"this purpose, none of them one of the test's fixed initial states, the same ones every time; each "
               f"episode is run as in the test), reported with the loss at one validation evaluation in about every "
               f"{probe_every} updates from update {probe_start} on; at a 50% success rate its standard error is "
               f"about {100 * math.sqrt(0.25 / probe.n_episodes):.0f} points. The test success rate is measured only "
               f"after training, in a separate process."))
        if avg is not None:
            task_facts += S4_FACTS.format(tau=avg.tau)
        if args.facts == "s3":
            task_facts += S3_FACTS
        validation_size = f"{len(val_idx)} frames from {len(val_eps)} held-out demonstrations"
        if probe is not None:
            validation_size += f" (the loss) and {probe.n_episodes} simulated episodes (the accuracy)"
        backend = args.backend
    if wrapped and backend.startswith(("replay:", "replay-program:")):
        # control arm: an earlier OPAL run's final program (replay:<run>/opal) or an edited copy of one
        # (replay-program:<program dir>) as a fixed recipe from update 0, no agent (opal.replay)
        kind, where = backend.split(":", 1)
        program = opal.final_program(where) if kind == "replay" else Path(where)
        if not (program / "updater.py").exists():
            raise SystemExit(f"no updater.py in {program}")
        print(f"[{now()}] replaying {program}", flush=True)
        opt = opal.replay(str(program), optimizer, policy, total_steps=args.steps, scheduler=scheduler,
                          run_dir=str(run / "opal"), clip_grad_norm=args.clip, validation=args.val_every)
    elif wrapped:
        opt = opal.wrap(optimizer, policy, total_steps=args.steps, goal=GOAL.format(suite=args.suite, n_tasks=n_tasks),
                        scheduler=scheduler, backend=backend, decisions=args.decisions, every=args.every,
                        run_dir=str(run / "opal"), clip_grad_norm=args.clip, validation=args.val_every,
                        validation_size=validation_size, task_facts=task_facts, train_size=f"{frames} frames",
                        batch_size=batch_total, epochs=round(args.steps * batch_total / frames, 1),
                        same_order_each_epoch=False)
    if ckpt:
        state = load_state(ckpt["path"] / "trainer_state.pt")
        scheduler.load_state_dict(state["scheduler"])
        if wrapped:
            opt.load_state_dict(load_state(ckpt["path"] / "opal_state.pt"))
        else:
            optimizer.load_state_dict(state["optimizer"])
        if avg is not None:
            if not (ckpt["path"] / "param_avg.pt").exists():
                raise SystemExit(f"{ckpt['path']} has no param_avg.pt: the parameter average cannot be continued")
            avg.load_state_dict(load_state(ckpt["path"] / "param_avg.pt"))
        print(f"[{now()}] resumed at update {start} from {ckpt['path']}", flush=True)
    else:
        val_seed = secrets.randbits(62) if args.val_seed is None else args.val_seed
        write_json(config_path, {"args": vars(args), "val_seed": val_seed, "code_sha256": code_digest(), "base_policy": str(BASE_POLICY),
                                 "train_episodes": train_eps, "val_episodes": val_eps, "val_frame_index": val_idx,
                                 "n_train_frames": len(train_ds), "n_trainable": n_trainable,
                                 "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                 "started": now()})
        write_json(run / "trainable_parameters.json", P.trainable_inventory(policy))

    loader = D.train_loader(train_ds, args.batch, args.data_seed, start * args.batch * args.grad_accum,
                            args.workers)
    batches = iter(loader)
    if not ckpt:  # update-0 checkpoint, so that any retry resumes this OPAL run instead of starting a new one
        save_checkpoint(run, 0, policy, optimizer, scheduler, opt, wrapped, args.milestone_every, avg)
    if ckpt:  # after iter(): building the iterator draws a base seed from the global CPU generator
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        # drop metrics rows written after the checkpoint by the interrupted attempt
        if metrics_path.exists():
            kept = [l for l in metrics_path.read_text().splitlines()
                    if json.loads(l).get("update", 0) <= start or "event" in json.loads(l)]
            metrics_path.write_text("".join(l + "\n" for l in kept))
    val_at = validation_updates(args.steps, args.val_every, args.data_seed if val_seed is None else val_seed)
    params = [p for g in optimizer.param_groups for p in g["params"]]
    probe_at = set()
    if probe is not None:
        probe_at = probe_updates(val_at, args.steps, probe_start, probe_every)
        write_json(run / "probe_plan.json", probe.describe() | {"start": probe_start, "every": probe_every,
                                                                "at": sorted(probe_at), "time": now()})
        print(f"[{now()}] probe: {probe.n_episodes} episodes ({probe.n_tasks} tasks x {probe.per_task}, "
              f"{probe.n_envs} environments) at updates {sorted(probe_at)}", flush=True)

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGHUP, lambda *_: stop.set())
    watch = None
    if os.environ.get("OPAL2_PHYSICAL_GPU") and args.yield_below_mb > 0:
        watch = GpuWatch(os.environ["OPAL2_PHYSICAL_GPU"], args.yield_below_mb)
        watch.start()

    def graceful_exit(update, reason, code=EXIT_RETRY):
        if update > start:
            save_checkpoint(run, update, policy, optimizer, scheduler, opt, wrapped, args.milestone_every, avg)
        try:
            print(f"[{now()}] stopping at update {update}: {reason}", flush=True)
        except OSError:
            pass
        if wrapped:
            opt.close(interrupted=True)
        append_jsonl(metrics_path, {"event": "interrupted", "update": update, "reason": reason, "time": now()})
        return code

    def run_probe(done):
        """The probe's success rate after update `done`, or None (skipped or failed; training goes on)."""
        from .probe import ProbeAborted

        if watch is not None:
            watch.probe_abort.clear()
        interrupted = lambda: stop.is_set() or (watch is not None and (watch.yield_now.is_set()
                                                                      or watch.probe_abort.is_set()))
        # its environments' renderers take GPU memory outside this process (evaluations: 15 environments ~8.2 GB),
        # and inference may add a little inside it: wait up to 10 minutes for room, so that neither this job nor a
        # neighbour on the card drops below the yield threshold
        need = (PROBE_MB_PER_ENV * probe.n_envs + PROBE_MB_EXTRA + args.yield_below_mb) * 2**20
        # room = the card's free memory plus this process's cached, unused memory (the last update's activations),
        # which empty_cache() hands back to the card for the probe (2026-11-30: a probe then needs little more card
        # memory than an update, and fits next to a 16 GB neighbour); nothing is handed back while waiting
        room = lambda: torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        waited = 0
        while room() < need and waited < 600 and not interrupted():
            time.sleep(30)
            waited += 30
        room_mb = room() >> 20
        if room_mb < need >> 20 or interrupted():
            print(f"[{now()}] u{done} probe skipped (card free memory {torch.cuda.mem_get_info()[0] >> 20} MiB, "
                  f"{room_mb} MiB with this process's cache)", flush=True)
            append_jsonl(metrics_path, {"update": done, "probe_skipped": f"room {room_mb} MiB", "time": now()})
            return None
        reserved = torch.cuda.memory_reserved()
        torch.cuda.empty_cache()
        returned = reserved - torch.cuda.memory_reserved()  # what the next update takes back
        free_start_mb = torch.cuda.mem_get_info()[0] >> 20
        torch.cuda.reset_peak_memory_stats()
        if watch is not None:
            watch.probing.set()
        try:
            res = probe.run(policy, should_stop=interrupted)
        except ProbeAborted:
            why = ("stop requested" if stop.is_set() or (watch is not None and watch.yield_now.is_set()) else
                   f"card free memory {watch.last_free} MiB" if watch is not None else "stopped")
            print(f"[{now()}] u{done} probe aborted ({why})", flush=True)
            append_jsonl(metrics_path, {"update": done, "probe_skipped": f"aborted: {why}", "time": now()})
            return None
        except Exception as exc:  # a broken probe must not stop the training
            print(f"[{now()}] u{done} probe failed: {exc!r}", flush=True)
            append_jsonl(metrics_path, {"update": done, "probe_skipped": f"failed: {exc!r}"[:2000], "time": now()})
            torch.cuda.empty_cache()
            return None
        finally:  # the probe's environments are closed by now (Probe.run): readings count towards a yield again
            if watch is not None:
                watch.probing.clear()
                # the next update takes back the memory handed to the card before the probe: if a neighbour has
                # taken it meanwhile, yield (retryable, at the next update) instead of running out of memory
                free = torch.cuda.mem_get_info()[0]
                if free < returned + args.yield_below_mb * 2**20:
                    watch.last_free = free >> 20
                    print(f"[{now()}] u{done} after the probe: card free memory {free >> 20} MiB, the next update "
                          f"takes back {returned >> 20} MiB: yielding", flush=True)
                    watch.yield_now.set()
        res |= {"update": done, "waited_sec": waited, "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
                "cache_returned_mb": returned >> 20, "card_free_at_start_mb": free_start_mb}
        write_json(run / "probes" / f"u{done:06d}.json", res)
        append_jsonl(metrics_path, {"update": done, "probe_success": res["success_rate"], "probe_n": res["n"],
                                    "probe_sec": res["seconds"], "probe_peak_mem_mb": res["peak_mem_mb"],
                                    "time": now()})
        print(f"[{now()}] u{done} probe success {res['successes']}/{res['n']} = {100 * res['success_rate']:.1f}% "
              f"({res['seconds']:.0f}s, peak {res['peak_mem_mb']:.0f}MB; per task "
              f"{[t['successes'] for t in res['per_task']]})", flush=True)
        return res["success_rate"]

    window = {"loss": 0.0, "n": 0, "t": time.time(), "data": 0.0}
    torch.cuda.reset_peak_memory_stats()
    update = start
    try:
        for update in range(start, args.steps):
            if stop.is_set():
                return graceful_exit(update, "signal", EXIT_STOPPED)
            if watch is not None and watch.yield_now.is_set():
                return graceful_exit(update, f"card free memory below {args.yield_below_mb} MiB "
                                             f"(last {watch.last_free} MiB)")
            if args.max_updates_this_run and update - start >= args.max_updates_this_run:
                return graceful_exit(update, "max-updates-this-run")
            if args.stop_at is not None and update >= args.stop_at:
                return graceful_exit(update, f"stop-at {args.stop_at}", EXIT_STOPPED)
            loss_sum = 0.0
            for _ in range(args.grad_accum):
                td = time.time()
                batch = preprocessor(D.images_to_float(next(batches)))
                window["data"] += time.time() - td
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, _ = policy(batch)
                (loss / args.grad_accum).backward()
                loss_sum = loss_sum + loss.detach().float()
            mean_loss = loss_sum / args.grad_accum
            grad_norm = None
            if wrapped:
                opt.step(loss=mean_loss)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(params, args.clip)
                optimizer.step()
            if avg is not None:
                avg.update()
            # OPAL: read the rates after opt.step() and before scheduler.step(); the program may own them.
            lrs = {g.get("name", str(i)): g.get("lr") for i, g in enumerate(opt.param_groups)}
            opt.zero_grad(set_to_none=True)
            scheduler.step()
            done = update + 1
            window["loss"] = window["loss"] + mean_loss  # stays on the device until the log step
            window["n"] += 1
            if done % args.log_every == 0:
                elapsed = time.time() - window["t"]
                row = {"update": done, "loss": float(window["loss"]) / window["n"], "lr": lrs,
                       "sec_per_update": elapsed / window["n"],
                       "data_sec_per_update": window["data"] / window["n"],
                       "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20, "time": now()}
                if grad_norm is not None:
                    row["grad_norm"] = float(grad_norm)
                append_jsonl(metrics_path, row)
                lr_text = " ".join(f"{k}={v:.2e}" if isinstance(v, float) else f"{k}={v}" for k, v in lrs.items())
                print(f"[{now()}] u{done} loss {row['loss']:.4f} lr {lr_text} "
                      f"{row['sec_per_update']:.2f}s/u (data {row['data_sec_per_update']:.2f}) "
                      f"peak {row['peak_mem_mb']:.0f}MB", flush=True)
                window = {"loss": 0.0, "n": 0, "t": time.time(), "data": 0.0}
            if done in val_at or done == args.steps:
                val_loss = validate(policy, preprocessor, val_batches, seed=12345)
                accuracy = None
                if done in probe_at:
                    t_probe = time.time()
                    accuracy = run_probe(done)
                    window["t"] += time.time() - t_probe  # keep the probe out of the next sec_per_update
                if wrapped:
                    opt.report_validation(loss=val_loss, accuracy=accuracy)
                row = {"update": done, "val_loss": val_loss}
                text = f"[{now()}] u{done} validation loss {val_loss:.4f}"
                if avg is not None:
                    # S4, after report_validation (which is to follow the evaluation of the current parameters)
                    with avg.swapped_in():
                        row["avg_val_loss"] = validate(policy, preprocessor, val_batches, seed=12345)
                    if wrapped:  # shown only to an agent: a replayed program must see what it saw in its own run
                        opt.log(avg_val_loss=row["avg_val_loss"], show_agent=args.backend.startswith("mailbox:"))
                    text += f", averaged parameters {row['avg_val_loss']:.4f}"
                append_jsonl(metrics_path, row | {"time": now()})
                print(text, flush=True)
            if done % args.ckpt_every == 0 or done == args.steps:
                save_checkpoint(run, done, policy, optimizer, scheduler, opt, wrapped, args.milestone_every, avg)
        update = args.steps
    except torch.cuda.OutOfMemoryError as exc:
        print(f"[{now()}] CUDA out of memory at update {update}: {exc}", flush=True)
        if wrapped:
            opt.close(interrupted=True)
        phys_free = torch.cuda.mem_get_info()[0]
        append_jsonl(metrics_path, {"event": "oom", "update": update, "time": now(), "phys_free_mb": phys_free >> 20})
        if args.mem_frac > 0 and phys_free > 2 * 2**30:
            # the card still had room: this job hit its own memory cap, which a retry cannot fix
            print(f"[{now()}] the job exceeds its own memory cap ({args.mem_frac:.3f} of the card); not retrying",
                  flush=True)
            return 1
        return EXIT_RETRY
    if wrapped:
        opt.close()
    write_json(run / "done.json", {"updates": args.steps, "time": now()})
    print(f"[{now()}] finished {args.steps} updates", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except torch.cuda.OutOfMemoryError as exc:  # e.g. while loading the model on a card that just filled up
        print(f"[{now()}] CUDA out of memory outside the update loop: {exc}", flush=True)
        sys.exit(EXIT_RETRY)
