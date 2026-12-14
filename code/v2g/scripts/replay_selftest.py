"""CPU check of the replay control arm: opal.replay loads an OPAL run's final program and drives a stand-in model whose
trainable parameters have the real names and shapes; the rates and betas must follow the program's own formulas.
    python scripts/replay_selftest.py <opal run folder> <trainable_parameters.json> [updates]
"""
import importlib.util
import json
import sys
import tempfile

import torch

import opal

run, inventory = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 700
TOTAL = 6000


class Node(torch.nn.Module):
    pass


root = Node()
for row in json.load(open(inventory)):
    *path, leaf = row["name"].split(".")
    m = root
    for part in path:
        if not hasattr(m, part):
            m.add_module(part, Node())
        m = getattr(m, part)
    m.register_parameter(leaf, torch.nn.Parameter(torch.randn(row["shape"]) * 0.01))
params = list(root.parameters())
optimizer = torch.optim.AdamW([{"params": params, "name": "all"}], lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1.0)

program = opal.final_program(run)
spec = importlib.util.spec_from_file_location("prog", program / "updater.py")
prog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prog)
print("program", program)

with tempfile.TemporaryDirectory() as tmp:
    opt = opal.replay(str(program), optimizer, root, total_steps=TOTAL, scheduler=scheduler, run_dir=tmp,
                      clip_grad_norm=1.0, validation=250)
    worst = 0.0
    g = torch.Generator().manual_seed(0)
    for u in range(1, steps + 1):
        loss = sum((p * torch.randn(p.shape, generator=g)).sum() for p in params) * 1e-3
        loss.backward()
        opt.step(loss=loss.detach())
        for grp in opt.param_groups:
            want = prog.PEAK_LR * prog.schedule(u, TOTAL) * prog.role_mult(grp["role"])
            worst = max(worst, abs(grp["lr"] - want) / want)
            assert tuple(grp["betas"]) == prog.betas_at(u), (u, grp["role"], grp["betas"])
        opt.zero_grad(set_to_none=True)
        scheduler.step()
        if u % 250 == 125:
            opt.report_validation(loss=1.0)
        if u in (1, 100, 600, steps):
            print(u, {grp["role"]: f"{grp['lr']:.2e}" for grp in opt.param_groups if grp["role"] in
                      ("lora_A.q_proj", "lora_B.q_proj", "head.action_in_proj.weight", "head.action_in_proj.bias")},
                  "beta1", opt.param_groups[0]["betas"][0])
    opt.close()
print(f"max relative lr error {worst:.2e} over {steps} updates; REPLAY SELFTEST OK")
