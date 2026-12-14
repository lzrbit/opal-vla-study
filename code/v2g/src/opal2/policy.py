"""π0.5 (LeRobot port of openpi's pi05_base) with LoRA adapters, and the optimizer's parameter groups.

LoRA (rank r, alpha r, no dropout, B initialised to zero, so step 0 equals the base model) on every attention and MLP
projection of the PaliGemma language model and of the action expert. The four action/time projections are trained at
full rank (PEFT modules_to_save). Frozen: the SigLIP vision tower, the multimodal projector, both lm_heads and the
action expert's adaRMS conditioning layers.
"""
from pathlib import Path

import torch

from .common import BASE_POLICY

LORA_TARGETS = {
    # language model + action expert: gradients flow through the 2B VLM (slow, more capacity)
    "all": (r"model\.paligemma_with_expert\.(paligemma\.model\.language_model|gemma_expert\.model)\.layers\.\d+\."
            r"(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"),
    # action expert only (LeRobot's default scope): the VLM is a frozen feature extractor
    "expert": r"model\.paligemma_with_expert\.gemma_expert\.model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)",
}
FULL_RANK_HEADS = ["action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"]


def load_config(chunk_size, n_action_steps, device, gradient_checkpointing=False, base_dir=BASE_POLICY):
    from lerobot.configs.policies import PreTrainedConfig

    cfg = PreTrainedConfig.from_pretrained(str(base_dir))
    cfg.chunk_size = int(chunk_size)
    cfg.n_action_steps = int(n_action_steps)
    cfg.device = device
    cfg.gradient_checkpointing = bool(gradient_checkpointing)
    cfg.pretrained_path = str(base_dir)  # wrap_with_peft refuses a policy without a pretrained path
    return cfg


def load_policy(*, chunk_size, n_action_steps, device="cuda", adapter=None, lora_rank=32, trainable=False,
                gradient_checkpointing=True, base_dir=BASE_POLICY, lora_scope="all"):
    """Return (policy, config). policy is a PeftModel when an adapter is loaded or created, else PI05Policy."""
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    cfg = load_config(chunk_size, n_action_steps, device, gradient_checkpointing and trainable, base_dir)
    policy = PI05Policy.from_pretrained(str(base_dir), config=cfg)
    policy.to(device)
    if adapter is not None:
        from peft import PeftModel

        policy = PeftModel.from_pretrained(policy, str(adapter), is_trainable=trainable)
    elif trainable:
        from peft import LoraConfig

        lora = LoraConfig(r=lora_rank, lora_alpha=lora_rank, lora_dropout=0.0, bias="none",
                          target_modules=LORA_TARGETS[lora_scope], modules_to_save=list(FULL_RANK_HEADS))
        policy = policy.wrap_with_peft(peft_config=lora)
    if not trainable:
        for p in policy.parameters():
            p.requires_grad_(False)
    policy.to(device)
    return policy, cfg


def merge_for_inference(policy):
    """Fold LoRA into the base weights (about 30% faster rollouts). Returns the plain PI05Policy."""
    from peft import PeftModel

    if isinstance(policy, PeftModel):
        policy = policy.merge_and_unload()
    policy.eval()
    return policy


def group_of(name):
    if ".language_model." in name:
        return "vlm_lora"
    if ".gemma_expert." in name:
        return "expert_lora"
    return "action_heads"


def param_groups(policy):
    """Trainable parameters in three named groups; every group starts with the same settings."""
    groups = {"vlm_lora": [], "expert_lora": [], "action_heads": []}
    for name, p in policy.named_parameters():
        if p.requires_grad:
            groups[group_of(name)].append(p)
    return [{"params": ps, "name": k} for k, ps in groups.items() if ps]


def trainable_inventory(policy):
    rows = []
    for name, p in policy.named_parameters():
        if p.requires_grad:
            rows.append({"name": name, "shape": list(p.shape), "dtype": str(p.dtype), "group": group_of(name)})
    return rows


def unwrap(policy):
    """The PI05Policy inside a PeftModel (LoRA layers are injected in place, so they stay active)."""
    from peft import PeftModel

    return policy.get_base_model() if isinstance(policy, PeftModel) else policy


def adapter_dirs(path):
    path = Path(path)
    return path if (path / "adapter_config.json").exists() else None
