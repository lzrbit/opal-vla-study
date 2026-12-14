"""Paths, LIBERO suite/task lookup, seeding and small I/O helpers shared by train.py and evaluate.py."""
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/data/lzr/NTU-OPAL/v2"))
BASE_POLICY = Path(os.environ.get("OPAL2_BASE_POLICY",
                                  "/data/lzr/NTU-AgenticRobot/checkpoints/pretrained/pi05_base_lerobot"))
LIBERO_DATA = Path(os.environ.get("OPAL2_LIBERO_DATA", "/data/lzr/NTU-AgenticRobot/datasets/libero_lerobot"))
DATASET_FPS = 10

# Retryable exit code: out of GPU memory or yielded the card to other jobs; resume from the last checkpoint.
EXIT_RETRY = 75
# Asked to stop (signal): do not retry.
EXIT_STOPPED = 76

_VAL_SALT = 0x5EED_0FA1_2026


def validation_updates(steps, every, seed):
    """Validation updates for OPAL's validation=N (kept out of train.py, which the agent can read)."""
    rng = np.random.default_rng([int(seed), _VAL_SALT])
    return {int(k * every + rng.integers(1, every + 1)) for k in range(steps // every)}


def normalize_text(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def suite_task_languages(suite):
    """Language instructions of a LIBERO suite, in task-id order."""
    from libero.libero import benchmark

    bench = benchmark.get_benchmark_dict()[suite]()
    return [bench.get_task(i).language for i in range(bench.n_tasks)]


def seed_everything(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def write_json(path, obj):
    """Atomic JSON write (tmp file + rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def wilson(successes, n, z=1.96):
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")
