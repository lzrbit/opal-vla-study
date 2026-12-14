"""Closed-loop success probe during training (S1, 2026-11-29).

At some of its validation times the training script runs a fixed set of episodes in simulation with the parameters
being trained and reports the success rate to OPAL as the validation accuracy (opt.report_validation(loss=...,
accuracy=...)). OPAL's agent otherwise sees only the flow-matching loss on held-out frames, which tracks the success
rate poorly (2026-11-29 analysis: ~0.003 of validation loss spans 15-20 points of success at u6000, with ~0.004 of
jitter between evaluations).

Initial states: drawn once per suite with LIBERO's own seeded random reset (the way its fixed init files were made)
and saved; none of them is one of the suite's fixed initial states (the 50 per task that evaluate.py uses), and every
probe of every run uses the same file, so probe results are paired across updates and runs.
  python -m opal2.probe make-states --suite libero_spatial --per-task 10 --seed 20261129 --out <file.npz>
  python -m opal2.probe check --states <file.npz> --adapter <adapter dir> --per-task 8 --out <result.json>
      (the probe of a finished adapter, to compare with its test success rate)

An episode follows evaluate.py: the same LiberoEnv settings, observation and action processing (LeRobot's
preprocess_observation, the env processors and the policy's pre/post-processors), step limit and replanning every
n_action_steps actions; the initial state is set with LIBERO's set_init_state, followed by LiberoEnv's settling steps.
Differences: the policy is the training model itself (LoRA not merged into the weights, eval mode, no gradients),
and the environments of all tasks run in one pool, one episode per environment per round (every environment starts
a round at the same time, as in evaluate.py).
"""
import argparse
import hashlib
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from .common import BASE_POLICY, now, write_json
from .libero_pool import EnvPool

# Seeds of the probe's episodes (environment reset) and flow noise; evaluate.py uses 1000 + 1000 * task + init state.
PROBE_SEED = 7_000_000


class ProbeAborted(Exception):
    """The training script asked the probe to stop (signal, or the card is short of memory)."""


def fixed_init_states(suite_name, task_id):
    """The suite's fixed initial states of one task (the ones evaluate.py uses), as LeRobot's LiberoEnv loads them."""
    from libero.libero import benchmark
    from lerobot.envs.libero import get_task_init_states

    suite = benchmark.get_benchmark_dict()[suite_name]()
    return np.asarray(get_task_init_states(suite, task_id), dtype=np.float64)


def draw_states(suite_name, task_id, seeds):
    """New initial states of one task: LIBERO's seeded random reset (np.random.seed, then the BDDL placement
    sampler), without rendering, and the simulator state right after it, as in LIBERO's init files."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = ControlEnv(bddl_file_name=bddl, use_camera_obs=False, has_renderer=False, has_offscreen_renderer=False,
                     control_freq=20, hard_reset=True)
    states = []
    try:
        for seed in seeds:
            env.seed(int(seed))
            env.reset()
            states.append(np.asarray(env.get_sim_state(), dtype=np.float64))
        # the same seed gives the same state (the draw is reproducible)
        env.seed(int(seeds[0]))
        env.reset()
        again = np.asarray(env.get_sim_state(), dtype=np.float64)
    finally:
        env.close()
    return np.stack(states), float(np.max(np.abs(again - states[0]))), task.language


def make_states(suite_name, per_task, seed, out):
    from libero.libero import benchmark

    if not 0 < per_task <= 100 or not 0 <= seed < 2**32 - 100 * 100 or not str(out).endswith(".npz"):
        raise SystemExit("need 0 < per_task <= 100, 0 <= seed < 2**32 - 10000 (np.random.seed) and an .npz file")
    n_tasks = benchmark.get_benchmark_dict()[suite_name]().n_tasks
    rows, report = [], []
    for tid in range(n_tasks):
        t0 = time.time()
        seeds = [seed + 100 * tid + j for j in range(per_task)]
        states, redraw_diff, language = draw_states(suite_name, tid, seeds)
        fixed = fixed_init_states(suite_name, tid)
        if states.shape[1] != fixed.shape[1]:
            raise SystemExit(f"task {tid}: drawn states have {states.shape[1]} entries, the fixed ones {fixed.shape[1]}")
        to_fixed = np.linalg.norm(states[:, None, :] - fixed[None, :, :], axis=2).min(axis=1)
        among = np.linalg.norm(states[:, None, :] - states[None, :, :], axis=2) + np.eye(per_task) * 1e9
        fixed_among = np.linalg.norm(fixed[:, None, :] - fixed[None, :, :], axis=2) + np.eye(len(fixed)) * 1e9
        report.append({"task_id": tid, "task": language, "min_dist_to_fixed": float(to_fixed.min()),
                       "min_dist_among_drawn": float(among.min()), "min_dist_among_fixed": float(fixed_among.min()),
                       "redraw_max_abs_diff": redraw_diff, "seconds": round(time.time() - t0, 1)})
        print(f"[{now()}] task {tid}: {per_task} states; nearest fixed state {to_fixed.min():.4f} "
              f"(fixed states among themselves: >= {fixed_among.min():.4f}); redraw diff {redraw_diff:.2e}", flush=True)
        rows.append(states)
    if len({r.shape[1] for r in rows}) == 1:
        arrays = {"states": np.stack(rows)}  # (n_tasks, per_task, state_dim)
        shape = list(arrays["states"].shape)
    else:  # e.g. libero_10 (2026-11-30): its tasks' scenes hold different objects, so the state sizes differ
        arrays = {f"states_{tid}": r for tid, r in enumerate(rows)}  # task tid: (per_task, its state size)
        shape = [list(r.shape) for r in rows]
    worst = min(r["min_dist_to_fixed"] for r in report)
    if worst < 1e-3:
        raise SystemExit(f"a drawn state is within {worst:.2e} of a fixed initial state")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays, n_tasks=np.array(n_tasks), suite=np.array(suite_name), seed=np.array(seed))
    write_json(out.with_suffix(".json"), {"suite": suite_name, "per_task": per_task, "seed": seed,
                                          "shape": shape, "sha256": file_sha256(out), "tasks": report,
                                          "made": now()})
    print(f"[{now()}] wrote {out} {shape}; nearest fixed state over all draws {worst:.4f}", flush=True)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----- environments ---------------------------------------------------------------------------------------------

def _worker(conn, suite_name, task_id, obs_size):
    """libero_pool._worker with one change: "reset" carries the initial state itself."""
    try:
        from libero.libero import benchmark
        from lerobot.envs.libero import LiberoEnv

        suite = benchmark.get_benchmark_dict()[suite_name]()
        env = LiberoEnv(task_suite=suite, task_id=task_id, task_suite_name=suite_name, obs_type="pixels_agent_pos",
                        observation_width=obs_size, observation_height=obs_size, init_states=True,
                        episode_index=0, n_envs=1)
        env._ensure_env()
        conn.send(("ready", {"task": env.task_description, "max_steps": int(env._max_episode_steps),
                             "state_dim": int(np.asarray(env._init_states).shape[1])}))
        while True:
            cmd, arg = conn.recv()
            if cmd == "reset":  # LiberoEnv.reset with init_states: reset, set_init_state(state), settling steps
                state, seed = arg
                env._init_states = np.asarray(state, dtype=np.float64)[None]
                env.init_state_id = 0
                obs, _ = env.reset(seed=int(seed))
                conn.send(("obs", (obs, False, False)))
            elif cmd == "step":
                obs, _, terminated, _, info = env.step(arg)
                conn.send(("obs", (obs, bool(terminated), bool(info.get("is_success", False)))))
            elif cmd == "close":
                env.close()
                conn.send(("closed", None))
                return
    except Exception:
        conn.send(("error", traceback.format_exc()))


class ProbePool(EnvPool):
    """Environment processes for several tasks in one pool (environment i runs task task_ids[i]); each reset sets an
    explicit initial state. step() and close() are EnvPool's."""

    def __init__(self, suite, task_ids, obs_size=256):  # not EnvPool.__init__: one pool for several tasks
        ctx = mp.get_context("spawn")
        self.n = len(task_ids)
        self.task_ids = list(task_ids)
        self.conns, self.procs = [], []
        try:
            for tid in self.task_ids:
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=_worker, args=(child, suite, tid, obs_size), daemon=True)
                proc.start()
                self.conns.append(parent)
                self.procs.append(proc)
            infos = [self._recv(c, "ready") for c in self.conns]
        except BaseException:
            for proc in self.procs:
                if proc.is_alive():
                    proc.kill()
            raise
        self.tasks = [info["task"] for info in infos]
        limits = {info["max_steps"] for info in infos}
        if len(limits) != 1:
            self.close()
            raise RuntimeError(f"{suite}: tasks with different step limits {limits}")
        self.max_steps = limits.pop()
        self.state_dims = [info["state_dim"] for info in infos]  # per environment (libero_10: they differ by task)

    def reset_to(self, states, seeds):
        for conn, state, seed in zip(self.conns, states, seeds):
            conn.send(("reset", (state, seed)))
        return [self._recv(c, "obs") for c in self.conns]


# ----- the probe ------------------------------------------------------------------------------------------------

class Probe:
    """The probe of one run: the initial states (n_tasks x per_task from a make-states file), the processors, and
    run(policy), which plays every episode once and returns the success rate."""

    def __init__(self, suite, states_path, per_task, envs_per_task, cfg, device="cuda"):
        data = np.load(states_path, allow_pickle=False)
        if str(data["suite"]) != suite:
            raise SystemExit(f"{states_path} holds initial states of {data['suite']}, not {suite}")
        if "states" in data:  # one array (n_tasks, per_task, state_dim)
            states = list(np.asarray(data["states"], dtype=np.float64))
        else:  # one array per task (state sizes that differ by task, e.g. libero_10)
            states = [np.asarray(data[f"states_{t}"], dtype=np.float64) for t in range(int(data["n_tasks"]))]
        fewest = min(len(s) for s in states)
        if per_task > fewest:
            raise SystemExit(f"{states_path} has {fewest} initial states for some task, fewer than {per_task}")
        self.suite = suite
        self.states_path = str(states_path)
        self.states_sha256 = file_sha256(states_path)
        self.states = [s[:per_task] for s in states]  # task t: (per_task, its state size)
        self.n_tasks, self.per_task = len(self.states), int(per_task)
        self.envs_per_task = int(envs_per_task)
        self.n_envs = self.n_tasks * self.envs_per_task
        self.n_episodes = self.n_tasks * self.per_task
        self.device = device

        from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
        from lerobot.envs.factory import make_env_pre_post_processors
        from lerobot.policies.factory import make_pre_post_processors

        # as evaluate.py builds them
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            cfg, pretrained_path=str(BASE_POLICY), preprocessor_overrides={"device_processor": {"device": device}})
        env_cfg = LiberoEnvConfig(task=suite, observation_height=256, observation_width=256)
        self.env_pre, self.env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)

    def describe(self):
        return {"states": self.states_path, "states_sha256": self.states_sha256, "per_task": self.per_task,
                "envs_per_task": self.envs_per_task, "n_episodes": self.n_episodes, "seed": PROBE_SEED}

    def run(self, policy, should_stop=lambda: False):
        """Play the probe's episodes with `policy` as it is (eval mode, no gradients) and return the results. The
        policy's training mode and the global torch RNG states are restored afterwards."""
        from lerobot.envs.utils import preprocess_observation
        from lerobot.utils.constants import ACTION

        from .evaluate import stack_obs

        t0 = time.time()
        was_training = policy.training
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        layout = [(t, k) for t in range(self.n_tasks) for k in range(self.envs_per_task)]  # env i -> (task, slot)
        episodes = []
        pool = None
        policy.eval()
        try:
            pool = ProbePool(self.suite, [t for t, _ in layout])
            dims = [self.states[t].shape[1] for t, _ in layout]
            if pool.state_dims != dims:
                raise RuntimeError(f"environment state sizes {pool.state_dims}, probe states {dims}")
            for r in range(math.ceil(self.per_task / self.envs_per_task)):
                js = [r * self.envs_per_task + k for _, k in layout]
                real = [j < self.per_task for j in js]
                use = [min(j, self.per_task - 1) for j in js]  # a padded environment replays a state, inactive
                states = [self.states[t][j] for (t, _), j in zip(layout, use)]
                seeds = [PROBE_SEED + 1000 * t + j for (t, _), j in zip(layout, use)]
                obs_list = [o[0] for o in pool.reset_to(states, seeds)]
                active = list(real)
                success = [False] * pool.n
                steps = [0] * pool.n
                policy.reset()
                torch.manual_seed(PROBE_SEED + r)
                for _ in range(pool.max_steps):
                    if not any(active):
                        break
                    if should_stop():
                        raise ProbeAborted()
                    observation = preprocess_observation(stack_obs(obs_list))
                    observation["task"] = list(pool.tasks)
                    observation = self.env_pre(observation)
                    observation = self.preprocessor(observation)
                    with torch.inference_mode():
                        action = policy.select_action(observation)
                    action = self.postprocessor(action)
                    action = self.env_post({ACTION: action})[ACTION]
                    action = action.to("cpu").numpy()
                    stepped = pool.step(action, active)
                    for i in range(pool.n):
                        if not active[i]:
                            continue
                        obs_i, terminated, is_success = stepped[i]
                        obs_list[i] = obs_i
                        steps[i] += 1
                        if is_success:
                            success[i] = True
                        if terminated or is_success:
                            active[i] = False
                for i, ((t, _), j) in enumerate(zip(layout, js)):
                    if real[i]:
                        episodes.append({"task_id": t, "state": j, "seed": seeds[i], "success": success[i],
                                         "steps": steps[i]})
        finally:
            if pool is not None:
                pool.close()
            policy.train(was_training)
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng)
                torch.cuda.empty_cache()
        per_task = []
        for t in range(self.n_tasks):
            mine = [e for e in episodes if e["task_id"] == t]
            per_task.append({"task_id": t, "successes": sum(e["success"] for e in mine), "n": len(mine)})
        s, n = sum(e["success"] for e in episodes), len(episodes)
        return {"successes": s, "n": n, "success_rate": s / n, "per_task": per_task, "episodes": episodes,
                "seconds": time.time() - t0, "probe": self.describe(), "finished": now()}


# ----- command line ---------------------------------------------------------------------------------------------

def check(args):
    """The probe of a finished adapter (LoRA not merged, as during training), to compare with its test success."""
    from . import policy as P

    policy, cfg = P.load_policy(chunk_size=args.chunk, n_action_steps=args.n_action_steps, device="cuda",
                                adapter=Path(args.adapter) if args.adapter != "none" else None, trainable=False)
    probe = Probe(args.suite, args.states, args.per_task, args.envs_per_task, cfg)
    res = probe.run(policy)
    res["adapter"] = args.adapter
    res["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
    write_json(args.out, res)
    print(f"[{now()}] probe of {args.adapter}: {res['successes']}/{res['n']} = {100 * res['success_rate']:.1f}% "
          f"({res['seconds']:.0f}s; per task {[p['successes'] for p in res['per_task']]})", flush=True)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-states", help="draw and save the probe's initial states (CPU only)")
    m.add_argument("--suite", required=True)
    m.add_argument("--per-task", type=int, default=10)
    m.add_argument("--seed", type=int, default=20261129)
    m.add_argument("--out", required=True)
    c = sub.add_parser("check", help="run the probe with a finished adapter")
    c.add_argument("--suite", default="libero_spatial")
    c.add_argument("--states", required=True)
    c.add_argument("--adapter", required=True, help="adapter folder, or 'none' for the base policy")
    c.add_argument("--per-task", type=int, default=8)
    c.add_argument("--envs-per-task", type=int, default=1)
    c.add_argument("--chunk", type=int, default=10)
    c.add_argument("--n-action-steps", type=int, default=5)
    c.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.cmd == "make-states":
        make_states(args.suite, args.per_task, args.seed, args.out)
        return 0
    return check(args)


if __name__ == "__main__":
    sys.exit(main())
