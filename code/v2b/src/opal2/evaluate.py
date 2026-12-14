"""Closed-loop LIBERO evaluation of π0.5 (base, or base + a LoRA adapter).

Standard protocol: every task of the suite x initial states 0..49 from LIBERO's fixed init files, the suite's step
limit (LeRobot TASK_SUITE_MAX_STEPS), replanning every --n-action-steps actions. Observation and action processing
are LeRobot's own (preprocess_observation, LiberoProcessorStep, the policy's saved pre/post-processors). Environments
run in parallel subprocesses; each episode's initial state is set explicitly. Results are written per task, so an
interrupted evaluation resumes at the next unfinished task.
"""
import argparse
import hashlib
import json
import signal
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import policy as P
from .common import BASE_POLICY, EXIT_RETRY, EXIT_STOPPED, now, wilson, write_json
from .libero_pool import EnvPool


def stack_obs(items):
    """Stack per-env observation dicts (nested) into the batched layout a gym vector env would produce."""
    first = items[0]
    if isinstance(first, dict):
        return {k: stack_obs([it[k] for it in items]) for k in first}
    return np.stack(items)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter", default="none", help="LoRA adapter folder, or 'none' for the base policy")
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--tasks", default="all", help="comma-separated task ids, or 'all'")
    p.add_argument("--episodes-per-task", type=int, default=50)
    p.add_argument("--first-init", type=int, default=0, help="first initial-state index")
    p.add_argument("--envs", type=int, default=25, help="parallel environments")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--chunk", type=int, default=10)
    p.add_argument("--n-action-steps", type=int, default=5)
    p.add_argument("--render", choices=["native", "single_sample"], default="native")
    p.add_argument("--out", required=True)
    p.add_argument("--mem-frac", type=float, default=float(os.environ.get("OPAL2_MEM_FRAC", "0") or 0))
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    if args.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, 0)
    torch.backends.cuda.matmul.allow_tf32 = True

    from libero.libero import benchmark
    from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.envs.utils import preprocess_observation
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.utils.constants import ACTION

    n_tasks = benchmark.get_benchmark_dict()[args.suite]().n_tasks
    task_ids = list(range(n_tasks)) if args.tasks == "all" else [int(t) for t in args.tasks.split(",")]
    adapter = None if args.adapter == "none" else Path(args.adapter)
    for s_ in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s_, lambda *_: sys.exit(EXIT_STOPPED))

    # Results of an earlier, interrupted evaluation are reused only under the same protocol.
    proto = {k: getattr(args, k) for k in ("suite", "episodes_per_task", "first_init", "seed", "chunk",
                                           "n_action_steps", "render")}
    proto["base_policy"] = str(BASE_POLICY)
    proto["adapter"] = None if adapter is None else str(adapter.resolve())
    proto["adapter_sha256"] = None if adapter is None else hashlib.sha256(
        (adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    h = hashlib.sha256()
    for name in ("evaluate.py", "policy.py", "libero_pool.py", "common.py"):
        h.update((Path(__file__).parent / name).read_bytes())
    proto["eval_code_sha256"] = h.hexdigest()
    cfg_path = out / "eval_config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text()).get("protocol")
        if old != proto:
            raise SystemExit(f"{out} was started with a different protocol: {old} vs {proto}")
    else:
        write_json(cfg_path, {"protocol": proto, "started": now()})
    with open(out / "launches.jsonl", "a") as f:
        f.write(json.dumps({"time": now(), "envs": args.envs, "tasks": args.tasks,
                            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\n")

    t0 = time.time()
    policy, cfg = P.load_policy(chunk_size=args.chunk, n_action_steps=args.n_action_steps, device=device,
                                adapter=adapter, trainable=False)
    policy = P.merge_for_inference(policy)
    preprocessor, postprocessor = make_pre_post_processors(
        cfg, pretrained_path=str(BASE_POLICY), preprocessor_overrides={"device_processor": {"device": device}})
    env_cfg = LiberoEnvConfig(task=args.suite, observation_height=256, observation_width=256)
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
    print(f"[{now()}] policy ready in {time.time() - t0:.0f}s (adapter={adapter})", flush=True)

    for tid in task_ids:
        task_file = out / f"task{tid:02d}.json"
        if task_file.exists():
            continue
        t_task = time.time()
        pool = EnvPool(args.suite, tid, args.envs, single_sample=(args.render == "single_sample"))
        episodes = []
        init_ids = list(range(args.first_init, args.first_init + args.episodes_per_task))
        for r0 in range(0, len(init_ids), args.envs):
            ids = init_ids[r0:r0 + args.envs]
            k = len(ids)
            padded = ids + [ids[-1]] * (args.envs - k)
            seeds = [args.seed + 1000 * tid + i for i in padded]
            results = pool.reset(padded, seeds)
            obs_list = [r[0] for r in results]
            active = [i < k for i in range(args.envs)]
            success = [False] * args.envs
            steps = [0] * args.envs
            policy.reset()
            torch.manual_seed(args.seed + 1000 * tid + ids[0])
            for _ in range(pool.max_steps):
                if not any(active):
                    break
                observation = preprocess_observation(stack_obs(obs_list))
                observation["task"] = [pool.task] * args.envs
                observation = env_pre(observation)
                observation = preprocessor(observation)
                with torch.inference_mode():
                    action = policy.select_action(observation)
                action = postprocessor(action)
                action = env_post({ACTION: action})[ACTION]
                action = action.to("cpu").numpy()
                stepped = pool.step(action, active)
                for i in range(args.envs):
                    if not active[i]:
                        continue
                    obs_i, terminated, is_success = stepped[i]
                    obs_list[i] = obs_i
                    steps[i] += 1
                    if is_success:
                        success[i] = True
                    if terminated or is_success:
                        active[i] = False
            for i in range(k):
                episodes.append({"task_id": tid, "init_state": ids[i], "seed": seeds[i], "success": success[i],
                                 "steps": steps[i]})
            print(f"[{now()}] task {tid} init {ids[0]}-{ids[-1]}: {sum(success[:k])}/{k} "
                  f"({time.time() - t_task:.0f}s)", flush=True)
        pool.close()
        n_succ = sum(e["success"] for e in episodes)
        write_json(task_file, {"task_id": tid, "task": pool.task, "max_steps": pool.max_steps,
                               "successes": n_succ, "episodes": episodes, "seconds": time.time() - t_task})

    summarize(out, task_ids)
    return 0


def summarize(out, task_ids):
    per_task, episodes = [], []
    for tid in task_ids:
        rec = json.loads((out / f"task{tid:02d}.json").read_text())
        per_task.append({"task_id": tid, "task": rec["task"], "successes": rec["successes"],
                         "n": len(rec["episodes"])})
        episodes.extend(rec["episodes"])
    s, n = sum(e["success"] for e in episodes), len(episodes)
    lo, hi = wilson(s, n)
    summary = {"successes": s, "n": n, "success_rate": s / n if n else None, "wilson95": [lo, hi],
               "per_task": per_task, "finished": now()}
    write_json(out / "summary.json", summary)
    print(f"[{now()}] overall {s}/{n} = {100 * s / n:.1f}% (95% CI {100 * lo:.1f}-{100 * hi:.1f})", flush=True)
    return summary


if __name__ == "__main__":
    try:
        sys.exit(main())
    except torch.cuda.OutOfMemoryError as exc:
        print(f"[{now()}] CUDA out of memory: {exc}", flush=True)
        sys.exit(EXIT_RETRY)
