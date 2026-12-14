"""CPU-only OPAL mailbox self-test: a tiny regression wrapped with backend="mailbox:<box>".

  python scripts/mailbox_selftest.py --decisions 1     # serve it with `opal broker <box> --ssh A100 --backend keep`
Checks that the server-side run and the Mac-side broker exchange requests and answers. No GPU, no data.
"""
import argparse
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch

import opal


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--box", default=os.path.join(os.environ.get("DATA_ROOT", "/data/lzr/NTU-OPAL/v2"), "mailbox"))
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--decisions", type=int, default=1)
    p.add_argument("--run-dir", default=None)
    args = p.parse_args()
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
    x = torch.randn(512, 8)
    y = (x[:, :1] * 2 - x[:, 1:2]).tanh()
    optim = torch.optim.AdamW(model.parameters(), lr=1e-2)
    opt = opal.wrap(optim, model, total_steps=args.steps, every=20, decisions=args.decisions,
                    goal="Mailbox connectivity self-test: a tiny MLP on synthetic regression; judged by final MSE.",
                    backend=f"mailbox:{args.box}", run_dir=args.run_dir,
                    backend_options=dict(broker_wait=600))
    for step in range(args.steps):
        idx = torch.randint(0, 512, (64,))
        loss = torch.nn.functional.mse_loss(model(x[idx]), y[idx])
        loss.backward()
        opt.step(loss=loss)
        opt.zero_grad()
    opt.close()
    print("selftest finished, final loss", float(torch.nn.functional.mse_loss(model(x), y)))


if __name__ == "__main__":
    main()
