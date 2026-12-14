"""CPU-only probe of the LeRobot π0.5 / LIBERO APIs used by opal2 (no GPU, no training)."""
import os
import re
import sys
import time
from collections import Counter

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch

BASE = os.environ["OPAL2_BASE_POLICY"]
DATA = os.environ["OPAL2_LIBERO_DATA"]


def main():
    t0 = time.time()
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.factory import make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(BASE)
    cfg.chunk_size = 10
    cfg.n_action_steps = 5
    cfg.device = "cpu"
    print("config.pretrained_path before:", getattr(cfg, "pretrained_path", None))
    if os.environ.get("PROBE_SKIP_MODEL") == "1":
        policy = None
    else:
        policy = PI05Policy.from_pretrained(BASE, config=cfg)
        print(f"loaded in {time.time() - t0:.1f}s; pretrained_path={policy.config.pretrained_path}")

    kinds = Counter()
    if policy is None:
        return probe_data(cfg, make_pre_post_processors, t0)
    examples = {}
    for name, mod in policy.named_modules():
        if isinstance(mod, torch.nn.Linear):
            key = re.sub(r"\.\d+\.", ".N.", name)
            kinds[key] += 1
            examples.setdefault(key, (name, tuple(mod.weight.shape), str(mod.weight.dtype)))
    for key, n in sorted(kinds.items()):
        print(f"LINEAR x{n:3d} {key}  e.g. {examples[key]}")
    total = sum(p.numel() for p in policy.parameters())
    print(f"total params {total/1e9:.3f}B")

    return probe_data(policy.config, make_pre_post_processors, t0)


def probe_data(cfg, make_pre_post_processors, t0):
    over = {"device_processor": {"device": "cpu"}}
    pre, post = make_pre_post_processors(cfg, pretrained_path=BASE, preprocessor_overrides=over)
    print("preprocessor steps:", [type(s).__name__ for s in pre.steps])
    print("postprocessor steps:", [type(s).__name__ for s in post.steps])

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    fps = 10
    ds = LeRobotDataset("local/libero", root=DATA, episodes=[0, 1],
                        delta_timestamps={"action": [i / fps for i in range(cfg.chunk_size)]},
                        return_uint8=True)
    print("dataset frames:", len(ds), "episodes:", ds.num_episodes)
    item = ds[0]
    for k, v in item.items():
        if torch.is_tensor(v):
            print(f"  item[{k}] {tuple(v.shape)} {v.dtype}")
        else:
            print(f"  item[{k}] {type(v).__name__} {str(v)[:80]}")
    loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    out = pre(batch)
    for k, v in out.items():
        if torch.is_tensor(v):
            print(f"  pre[{k}] {tuple(v.shape)} {v.dtype} min={v.float().min().item():.3f} max={v.float().max().item():.3f}")
        else:
            print(f"  pre[{k}] {type(v).__name__}")
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    sys.exit(main())
