"""Simulator renders for the technical report's figures. Not part of the experiments.

Stage 'rollouts': for each (suite, task, run), rerun the first evaluation batch of that task with the run's final
adapter: initial states 0-24, 25 parallel environments, and the environment seeds and torch seed that evaluate.py uses
for that batch. The MuJoCo state of every environment is recorded after reset and after every step, and each
episode's outcome is compared with the recorded u6000 evaluation. evaluate.py, policy.py and libero_pool.py are
imported unchanged; the environment worker below is libero_pool._worker with the simulator state added to each reply.

Stage 'frames': pick episodes in which the first run listed for a task succeeded and the second failed (from the same
initial state), replay their recorded states in one LIBERO environment at high resolution, and write the agent-view
and wrist-camera frames plus a contact sheet per episode.

  source <CODE_ROOT>/v2/env.sh
  python -m opal2.launch --name figrender -- python render_rollouts.py --out OUT --stage all \
      --jobs l10:7:e1_10_lr8e-4_s0,e1_10_opal_s0,e1_10_static_s0 spatial:3:...
"""
import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path

import numpy as np

V2 = Path("<DATA_ROOT>")
SUITES = {"spatial": "libero_spatial", "object": "libero_object", "goal": "libero_goal", "l10": "libero_10"}
# The u6000 evaluation protocol (every eval_config.json of the paper's runs): 25 envs, seed 1000, chunk 10, 5 steps.
N_ENVS, SEED, CHUNK, N_ACTION_STEPS = 25, 1000, 10, 5
CAMERAS = (("agentview_image", "agent"), ("robot0_eye_in_hand_image", "wrist"))


def sim_state(env):
    inner = env._env
    if hasattr(inner, "get_sim_state"):
        return np.asarray(inner.get_sim_state(), dtype=np.float64).copy()
    return np.asarray(inner.env.sim.get_state().flatten(), dtype=np.float64).copy()


def _worker(conn, suite_name, task_id, obs_size):
    try:
        from libero.libero import benchmark
        from lerobot.envs.libero import LiberoEnv

        suite = benchmark.get_benchmark_dict()[suite_name]()
        env = LiberoEnv(task_suite=suite, task_id=task_id, task_suite_name=suite_name, obs_type="pixels_agent_pos",
                        observation_width=obs_size, observation_height=obs_size, init_states=True,
                        episode_index=0, n_envs=1)
        env._ensure_env()
        conn.send(("ready", {"task": env.task_description, "max_steps": int(env._max_episode_steps)}))
        while True:
            cmd, arg = conn.recv()
            if cmd == "reset":
                init_id, seed = arg
                env.init_state_id = int(init_id)
                obs, _ = env.reset(seed=int(seed))
                conn.send(("obs", (obs, False, False, sim_state(env))))
            elif cmd == "step":
                obs, _, terminated, _, info = env.step(arg)
                conn.send(("obs", (obs, bool(terminated), bool(info.get("is_success", False)), sim_state(env))))
            elif cmd == "close":
                env.close()
                conn.send(("closed", None))
                return
    except Exception:
        conn.send(("error", traceback.format_exc()))


class RecPool:
    """libero_pool.EnvPool with the recording worker."""

    def __init__(self, suite, task_id, n, obs_size=256):
        ctx = mp.get_context("spawn")
        self.n = n
        self.conns, self.procs = [], []
        for _ in range(n):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, suite, task_id, obs_size), daemon=True)
            proc.start()
            self.conns.append(parent)
            self.procs.append(proc)
        infos = [self._recv(c, "ready") for c in self.conns]
        self.task = infos[0]["task"]
        self.max_steps = infos[0]["max_steps"]

    @staticmethod
    def _recv(conn, expect):
        kind, payload = conn.recv()
        if kind == "error":
            raise RuntimeError(f"LIBERO worker failed:\n{payload}")
        if kind != expect:
            raise RuntimeError(f"LIBERO worker sent {kind!r}, expected {expect!r}")
        return payload

    def reset(self, init_ids, seeds):
        for conn, k, s in zip(self.conns, init_ids, seeds):
            conn.send(("reset", (k, s)))
        return [self._recv(c, "obs") for c in self.conns]

    def step(self, actions, active):
        for i, conn in enumerate(self.conns):
            if active[i]:
                conn.send(("step", actions[i]))
        return [self._recv(conn, "obs") if active[i] else None for i, conn in enumerate(self.conns)]

    def close(self):
        for conn in self.conns:
            try:
                conn.send(("close", None))
            except Exception:
                pass
        for conn, proc in zip(self.conns, self.procs):
            try:
                if conn.poll(30):
                    conn.recv()
            except Exception:
                pass
            proc.join(timeout=30)
            if proc.is_alive():
                proc.kill()


def parse_jobs(jobs):
    out = []
    for job in jobs:
        key, tid, runs = job.split(":")
        out.append((key, int(tid), runs.split(",")))
    return out


def rollouts(args):
    import torch
    from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.envs.utils import preprocess_observation
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.utils.constants import ACTION
    from opal2 import policy as P
    from opal2.common import BASE_POLICY
    from opal2.evaluate import stack_obs

    frac = float(os.environ.get("OPAL2_MEM_FRAC", "0") or 0)
    if frac > 0:
        torch.cuda.set_per_process_memory_fraction(frac, 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for key, tid, runs in parse_jobs(args.jobs):
        suite = SUITES[key]
        for run in runs:
            dst = out / f"{run}_task{tid:02d}.npz"
            if dst.exists():
                continue
            adapter = V2 / "runs" / run / "milestones" / "u006000" / "adapter"
            proto = json.loads((V2 / "evals" / f"{run}_u6000_n50" / "eval_config.json").read_text())["protocol"]
            assert Path(proto["adapter"]) == adapter, (proto["adapter"], str(adapter))
            assert (proto["suite"], proto["seed"], proto["chunk"], proto["n_action_steps"], proto["render"]) == \
                (suite, SEED, CHUNK, N_ACTION_STEPS, "native"), proto
            t0 = time.time()
            policy, cfg = P.load_policy(chunk_size=CHUNK, n_action_steps=N_ACTION_STEPS, device="cuda",
                                        adapter=adapter, trainable=False)
            policy = P.merge_for_inference(policy)
            preprocessor, postprocessor = make_pre_post_processors(
                cfg, pretrained_path=str(BASE_POLICY), preprocessor_overrides={"device_processor": {"device": "cuda"}})
            env_cfg = LiberoEnvConfig(task=suite, observation_height=256, observation_width=256)
            env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
            pool = RecPool(suite, tid, N_ENVS)
            ids = list(range(N_ENVS))
            seeds = [SEED + 1000 * tid + i for i in ids]
            results = pool.reset(ids, seeds)
            obs_list = [r[0] for r in results]
            states = [[r[3]] for r in results]
            active, success, steps = [True] * N_ENVS, [False] * N_ENVS, [0] * N_ENVS
            policy.reset()
            torch.manual_seed(SEED + 1000 * tid + ids[0])
            for _ in range(pool.max_steps):
                if not any(active):
                    break
                observation = preprocess_observation(stack_obs(obs_list))
                observation["task"] = [pool.task] * N_ENVS
                observation = env_pre(observation)
                observation = preprocessor(observation)
                with torch.inference_mode():
                    action = policy.select_action(observation)
                action = postprocessor(action)
                action = env_post({ACTION: action})[ACTION]
                action = action.to("cpu").numpy()
                stepped = pool.step(action, active)
                for i in range(N_ENVS):
                    if not active[i]:
                        continue
                    obs_i, terminated, is_success, st = stepped[i]
                    obs_list[i] = obs_i
                    steps[i] += 1
                    states[i].append(st)
                    if is_success:
                        success[i] = True
                    if terminated or is_success:
                        active[i] = False
            pool.close()
            rec = json.loads((V2 / "evals" / f"{run}_u6000_n50" / f"task{tid:02d}.json").read_text())["episodes"]
            rec = {int(e["init_state"]): bool(e["success"]) for e in rec}
            meta = {"run": run, "suite": suite, "task_id": tid, "task": pool.task, "max_steps": pool.max_steps,
                    "init_states": ids, "seeds": seeds, "success": success, "steps": steps,
                    "eval_success": [rec[i] for i in ids], "match": sum(rec[i] == success[i] for i in ids),
                    "seconds": round(time.time() - t0, 1)}
            np.savez_compressed(dst, **{f"states_{i:02d}": np.stack(states[i]) for i in ids})
            (out / f"{run}_task{tid:02d}.json").write_text(json.dumps(meta, indent=1))
            print(f"{run} task {tid}: rerun {sum(success)}/25, eval {sum(meta['eval_success'])}/25, "
                  f"same outcome {meta['match']}/25, {meta['seconds']:.0f}s", flush=True)
            del policy
            torch.cuda.empty_cache()


def regen(env, state):
    inner = env._env
    if hasattr(inner, "regenerate_obs_from_state"):
        return inner.regenerate_obs_from_state(state)
    sim = inner.env.sim
    sim.set_state_from_flattened(state)
    sim.forward()
    return inner.env._get_observations(force_update=True)


def select(out, key, tid, runs, per_task):
    """Initial states where runs[0] succeeded and runs[1] failed in the rerun; failures of runs[2:] ranked first."""
    metas = [json.loads((out / f"{r}_task{tid:02d}.json").read_text()) for r in runs]
    cand = [i for i in range(N_ENVS) if metas[0]["success"][i] and not metas[1]["success"][i]]
    cand.sort(key=lambda i: (-sum(not m["success"][i] for m in metas[2:]), metas[0]["steps"][i]))
    return cand[:per_task], metas


def frames(args):
    from libero.libero import benchmark
    from lerobot.envs.libero import LiberoEnv
    from PIL import Image

    out = Path(args.out)
    fdir = out / "frames"
    fdir.mkdir(parents=True, exist_ok=True)
    picks = {}
    for key, tid, runs in parse_jobs(args.jobs):
        suite = SUITES[key]
        inits, metas = select(out, key, tid, runs, args.per_task)
        picks[f"{key}:{tid}"] = {"task": metas[0]["task"], "inits": inits, "runs": runs,
                                 "success": {m["run"]: [m["success"][i] for i in inits] for m in metas},
                                 "steps": {m["run"]: [m["steps"][i] for i in inits] for m in metas}}
        if not inits:
            print(f"{key} task {tid}: no initial state where {runs[0]} succeeded and {runs[1]} failed", flush=True)
            continue
        env = LiberoEnv(task_suite=benchmark.get_benchmark_dict()[suite](), task_id=tid, task_suite_name=suite,
                        obs_type="pixels_agent_pos", observation_width=args.size, observation_height=args.size,
                        init_states=True, episode_index=0, n_envs=1,
                        camera_name=",".join(c for c, _ in CAMERAS))
        env._ensure_env()
        for init in inits:
            for run in runs:
                d = fdir / f"{run}_task{tid:02d}_init{init:02d}"
                if (d / "done").exists():
                    continue
                d.mkdir(parents=True, exist_ok=True)
                st = np.load(out / f"{run}_task{tid:02d}.npz")[f"states_{init:02d}"]
                env.init_state_id = init
                env.reset(seed=SEED + 1000 * tid + init)
                ks = sorted(set(range(0, len(st), args.every)) | {len(st) - 1})
                thumbs = []
                for k in ks:
                    raw = regen(env, st[k])
                    for cam, tag in CAMERAS:
                        img = np.ascontiguousarray(raw[cam][::-1, ::-1])
                        Image.fromarray(img).save(d / f"{tag}_{k:04d}.jpg", quality=94)
                        if tag == "agent":
                            thumbs.append(Image.fromarray(img).resize((192, 192)))
                cols = 10
                rows = (len(thumbs) + cols - 1) // cols
                sheet = Image.new("RGB", (cols * 192, rows * 192), "white")
                for j, t in enumerate(thumbs):
                    sheet.paste(t, ((j % cols) * 192, (j // cols) * 192))
                sheet.save(fdir / f"sheet_{run}_task{tid:02d}_init{init:02d}.jpg", quality=85)
                (d / "done").write_text(json.dumps({"frames": ks, "n_states": len(st)}))
                print(f"frames {run} task {tid} init {init}: {len(ks)} steps", flush=True)
        env.close()
    (out / "picks.json").write_text(json.dumps(picks, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--stage", choices=["rollouts", "frames", "all"], default="all")
    p.add_argument("--jobs", nargs="+", required=True, help="suite:task:run1,run2[,run3...]")
    p.add_argument("--per-task", type=int, default=2)
    p.add_argument("--every", type=int, default=4, help="render every k-th step")
    p.add_argument("--size", type=int, default=1024)
    args = p.parse_args()
    if args.stage in ("rollouts", "all"):
        rollouts(args)
    if args.stage in ("frames", "all"):
        frames(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
