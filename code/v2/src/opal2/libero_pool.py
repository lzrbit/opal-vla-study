"""Parallel LIBERO environments (LeRobot's LiberoEnv) in spawned subprocesses, with explicit per-episode initial
states and no autoreset: a finished environment is simply not stepped again until the next reset."""
import multiprocessing as mp
import traceback


def configure_single_sample_render():
    """Turn off MSAA in robosuite's offscreen framebuffer so rendering is bit-reproducible."""
    import functools

    from robosuite.utils.binding_utils import MjRenderContext

    original = MjRenderContext._set_mujoco_context_and_buffers

    @functools.wraps(original)
    def allocate(context):
        context.model._model.vis.quality.offsamples = 0
        original(context)

    MjRenderContext._set_mujoco_context_and_buffers = allocate


def _worker(conn, suite_name, task_id, obs_size, single_sample):
    try:
        if single_sample:
            configure_single_sample_render()
        from libero.libero import benchmark
        from lerobot.envs.libero import LiberoEnv

        suite = benchmark.get_benchmark_dict()[suite_name]()
        env = LiberoEnv(task_suite=suite, task_id=task_id, task_suite_name=suite_name, obs_type="pixels_agent_pos",
                        observation_width=obs_size, observation_height=obs_size, init_states=True,
                        episode_index=0, n_envs=1)
        env._ensure_env()
        conn.send(("ready", {"task": env.task_description, "max_steps": int(env._max_episode_steps),
                             "n_init": int(len(env._init_states))}))
        while True:
            cmd, arg = conn.recv()
            if cmd == "reset":
                init_id, seed = arg
                env.init_state_id = int(init_id)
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


class EnvPool:
    def __init__(self, suite, task_id, n, obs_size=256, single_sample=False):
        ctx = mp.get_context("spawn")
        self.n = n
        self.conns, self.procs = [], []
        for _ in range(n):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, suite, task_id, obs_size, single_sample), daemon=True)
            proc.start()
            self.conns.append(parent)
            self.procs.append(proc)
        infos = [self._recv(c, "ready") for c in self.conns]
        self.task = infos[0]["task"]
        self.max_steps = infos[0]["max_steps"]
        self.n_init = infos[0]["n_init"]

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
