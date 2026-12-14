"""LIBERO demonstrations (LeRobot v3 dataset) for one suite: episode-level train/validation split, a resumable
sampler, and a fixed validation set."""
import glob
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from .common import DATASET_FPS, LIBERO_DATA, normalize_text, suite_task_languages

CAMERA_KEYS = ("observation.images.image", "observation.images.image2")


def suite_episodes(suite, root=LIBERO_DATA):
    """[(episode_index, task_id, length)] of the demonstrations whose instruction belongs to `suite`."""
    import pyarrow.parquet as pq

    languages = suite_task_languages(suite)
    want = {normalize_text(text): tid for tid, text in enumerate(languages)}
    episodes = []
    files = sorted(glob.glob(str(root / "meta" / "episodes" / "chunk-*" / "*.parquet")))
    for path in files:
        table = pq.read_table(path, columns=["episode_index", "tasks", "length"]).to_pydict()
        for ep, tasks, length in zip(table["episode_index"], table["tasks"], table["length"]):
            tid = want.get(normalize_text(tasks[0]))
            if tid is not None:
                episodes.append((int(ep), tid, int(length)))
    found = {tid for _, tid, _ in episodes}
    missing = [languages[t] for t in range(len(languages)) if t not in found]
    if missing:
        raise RuntimeError(f"{suite}: no demonstrations for {missing}")
    return sorted(episodes)


def split_episodes(episodes, holdout_per_task, seed):
    """Hold out `holdout_per_task` whole episodes per task (seeded) for validation."""
    rng = np.random.default_rng(seed)
    by_task = defaultdict(list)
    for ep, tid, _ in episodes:
        by_task[tid].append(ep)
    val = []
    for tid in sorted(by_task):
        eps = sorted(by_task[tid])
        pick = rng.choice(len(eps), size=min(holdout_per_task, len(eps) - 1), replace=False)
        val.extend(eps[i] for i in sorted(pick))
    held = set(val)
    train = sorted(ep for ep, _, _ in episodes if ep not in held)
    return train, sorted(val)


def make_dataset(episodes, chunk_size, root=LIBERO_DATA):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset(
        "local/libero", root=str(root), episodes=list(episodes),
        delta_timestamps={"action": [i / DATASET_FPS for i in range(chunk_size)]},
        return_uint8=True, video_backend="pyav",
    )


class EpochPermutationSampler(Sampler):
    """Endless index stream: epoch e is a fixed permutation seeded by (seed, e). `start` is the global position, so a
    resumed run continues with exactly the samples an uninterrupted run would have drawn."""

    def __init__(self, n, seed, start=0):
        self.n, self.seed, self.start = int(n), int(seed), int(start)

    def __iter__(self):
        pos = self.start
        while True:
            epoch, offset = divmod(pos, self.n)
            perm = np.random.default_rng([self.seed, epoch]).permutation(self.n)
            for i in perm[offset:]:
                yield int(i)
            pos = (epoch + 1) * self.n


def train_loader(dataset, batch_size, seed, start_sample, workers):
    sampler = EpochPermutationSampler(len(dataset), seed, start_sample)
    kwargs = dict(batch_size=batch_size, sampler=sampler, num_workers=workers, drop_last=True, pin_memory=True)
    if workers > 0:
        kwargs.update(persistent_workers=True, prefetch_factor=4)
    return DataLoader(dataset, **kwargs)


def images_to_float(batch):
    """Same conversion as lerobot-train: uint8 camera frames -> float32 in [0, 1], before the preprocessor."""
    for key in CAMERA_KEYS:
        if key in batch and batch[key].dtype == torch.uint8:
            batch[key] = batch[key].to(dtype=torch.float32) / 255.0
    return batch


def fixed_batches(dataset, n_frames, batch_size, seed):
    """A fixed, ordered set of validation frames (seeded uniform sample), collated into CPU batches."""
    rng = np.random.default_rng([seed, 4242])
    n = min(n_frames, len(dataset))
    idx = sorted(rng.choice(len(dataset), size=n, replace=False).tolist())
    batches = []
    for s in range(0, n, batch_size):
        items = [dataset[i] for i in idx[s:s + batch_size]]
        batches.append(torch.utils.data.default_collate(items))
    return batches, idx
