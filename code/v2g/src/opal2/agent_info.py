"""What OPAL's agent may be told beyond the base task description (S3, S4), and the parameter average behind S4.

OPAL copies the training script itself (train.py) into the agent's workspace (reference/training_script_train.py), and
the agent reads it. This module is not copied: nothing here reaches the agent unless train.py passes it in task_facts
(S3_FACTS with --facts s3, S4_FACTS with --avg-tau). So keep train.py free of the project's history (results,
analyses, plans, other runs): 2026-11-30 the agent of B1 (Spatial, S1-S3) noted the S4 code in the script, which also
held a comment about another run's decision log and the S4 text; B1 was stopped at about u100 and restarted after
those moved here.

S3 (2026-11-30): two general facts. The first is a published, general effect (Wu, Ren, Liao and Grosse, "Understanding
Short-Horizon Bias in Stochastic Meta-Optimization", ICLR 2018), with the loss pattern of constant-then-decay schedules
(Hägele et al., "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations", NeurIPS 2024; added after
the Libero-10 decision log, where three cuts were each read as an improvement because the loss dropped right after
them); the second describes the model. Neither says how to set anything, and nothing in the text comes from this
project's runs (no learning rate, no result of the sweeps or of the ablations).

v2g (2026-12-03, B2b): a copy of v2b whose only change is one more sentence at the end of S3_FACTS: where the
starting optimizer of the opalp8x arm comes from (the sweep of the static recipe's single peak learning rate on
LIBERO-Spatial seed 0, where 8e-4 was the best of six peaks). Unlike the rest of S3_FACTS it does come from this
project's runs, on purpose: B2b asks whether OPAL, told that its starting recipe is the tuned one, keeps it and adds
to it (in B2, without this sentence, two of three agents cut the pretrained heads' rates at their first decision
because 8e-4 looked large for pretrained weights). Use this copy only with the opalp8x arm: the sentence names
8e-4.

S4 (2026-11-30): avg_val_loss, the validation loss of an exponential moving average of the trained parameters
(ParamAverage), measured at every validation on the same frames with the same noise; S4_FACTS describes the reading
and one published, general fact (Defazio et al., "The Road Less Scheduled", NeurIPS 2024: averaged iterates can replace
a decaying schedule). It says nothing about how to set anything. The training never reads the average: it is copied
into the parameters only to measure avg_val_loss or to save it as an adapter (milestones/*/adapter_avg), and the
parameters get back their exact values right after (swapped_in). It is saved with every checkpoint (param_avg.pt), so
a resumed run continues it.
"""
import contextlib

import torch

S3_FACTS = (
    " Two general facts. (1) Short-horizon bias (Wu et al., ICLR 2018): lowering the learning rate in the middle of "
    "training usually lowers the training and validation loss within a few hundred updates, because the updates "
    "become less noisy; that immediate drop does not show that the loss or the success rate after the last update "
    "will be better, since a run that keeps a higher learning rate for longer can still end lower once its learning "
    "rate is annealed. Readings taken soon after a learning-rate change therefore say little about that change's "
    "effect on the final result. This holds for success rates measured during training as well as for losses. "
    "Likewise, a loss that stalls at a fixed learning rate and then drops right after a cut is the usual pattern "
    "whether or not the cut improves the final result: with a constant learning rate followed by a final decay, the "
    "loss improves only slowly during the constant phase and drops sharply during the decay, and such runs end about "
    "as well as cosine schedules (Hägele et al., NeurIPS 2024). (2) action_heads are the only trained parameters that "
    "act directly on the action "
    "chunk and the flow-matching time: action_in_proj maps the noisy action chunk into the action expert, "
    "action_out_proj maps the expert's output to the predicted flow, and time_mlp_in and time_mlp_out embed the "
    "time; like the rest of the model they come from pretraining on other robots."
    " One more fact, about this run's starting optimizer: its settings (AdamW with one peak learning rate of 8e-4 "
    "for every trained parameter, the action_heads included, a linear warmup over the first 500 updates, then a "
    "cosine decay to 0.1 of the peak at the last update) were chosen by a sweep of that single peak on "
    "LIBERO-Spatial (seed 0), with the same model, LoRA setup, batch size and number of updates as this run: of "
    "5e-5, 1e-4, 2e-4, 4e-4, 8e-4 and 1.6e-3, the peak 8e-4 gave the highest success rate after the last update."
)

S4_FACTS = (
    " Also measured at every validation, and shown as avg_val_loss: the validation loss, on the same frames with the "
    "same noise, of an exponential moving average of the trained parameters (time constant {tau} updates, started from "
    "the initial parameters at update 0); it is only measured, the training never uses it. Averaging removes much of "
    "the noise of the updates, so this reading is closer to the loss the run would reach if its learning rate were "
    "annealed now (averaged iterates can stand in for a decaying schedule: Defazio et al., NeurIPS 2024); it lags the "
    "current parameters by about {tau} updates, so it reads higher than the validation loss while that still falls "
    "fast."
)


class ParamAverage:
    """An exponential moving average (float32, on the card) of the trained parameters, updated after every update."""

    def __init__(self, policy, tau):
        named = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
        self.names = [n for n, _ in named]
        self.params = [p for _, p in named]
        self.tau = int(tau)
        with torch.no_grad():
            self.avg = [p.detach().float().clone() for p in self.params]

    @torch.no_grad()
    def update(self):
        torch._foreach_lerp_(self.avg, [p.detach().float() for p in self.params], 1.0 / self.tau)

    @contextlib.contextmanager
    def swapped_in(self):
        with torch.no_grad():
            saved = [p.detach().clone() for p in self.params]
            for p, a in zip(self.params, self.avg):
                p.copy_(a)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, s in zip(self.params, saved):
                    p.copy_(s)

    def state_dict(self):
        return {"tau": self.tau, "avg": {n: a.detach().cpu() for n, a in zip(self.names, self.avg)}}

    def load_state_dict(self, state):
        avg = state["avg"]
        if set(avg) != set(self.names) or int(state["tau"]) != self.tau:
            raise SystemExit(f"parameter average: saved tau {state['tau']} / {len(avg)} tensors, this run tau "
                             f"{self.tau} / {len(self.names)} tensors (differing names, first 5: "
                             f"{sorted(set(avg) ^ set(self.names))[:5]})")
        with torch.no_grad():
            for n, a in zip(self.names, self.avg):
                a.copy_(avg[n])
